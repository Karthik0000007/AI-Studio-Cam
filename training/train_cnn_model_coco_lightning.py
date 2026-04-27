import os, torch, optuna, json, random
import torch.nn as nn
from torch.utils.data import DataLoader, Dataset, random_split, WeightedRandomSampler
from torchvision import transforms
from PIL import Image
from datetime import datetime
from collections import defaultdict

import lightning as L


def get_transforms(train=True):
    """Get image transforms"""
    if train:
        return transforms.Compose([
            transforms.RandomResizedCrop(224, scale=(0.8, 1.0)),
            transforms.RandomHorizontalFlip(p=0.5),
            transforms.ColorJitter(brightness=0.2, contrast=0.2, saturation=0.2, hue=0.1),
            transforms.ToTensor(),
            transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225])
        ])
    else:
        return transforms.Compose([
            transforms.Resize((224, 224)),
            transforms.ToTensor(),
            transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225])
        ])


class COCODataset(Dataset):

    def __init__(self, root_dir, annotation_file, transform=None, max_samples=None):
        self.root_dir, self.transform = root_dir, transform
        
        with open(annotation_file, 'r') as f:
            coco_data = json.load(f)
        
        # Create mappings
        self.categories = {cat['id']: cat['name'] for cat in coco_data['categories']}
        self.class_names = list(self.categories.values())
        image_info = {img['id']: img['file_name'] for img in coco_data['images']}
        
        # Group annotations by image
        image_labels = defaultdict(set)
        for ann in coco_data['annotations']:
            if ann['category_id'] in self.categories:
                image_labels[ann['image_id']].add(ann['category_id'])
        
        # Create samples with multi-hot labels
        class_to_idx = {name: idx for idx, name in enumerate(self.class_names)}
        image_samples = {}

        for image_id, category_ids in image_labels.items():
            if image_id in image_info:
                image_path = os.path.join(root_dir, image_info[image_id])
                if os.path.exists(image_path):
                    label_vector = torch.zeros(len(self.class_names))
                    for cat_id in category_ids:
                        class_idx = class_to_idx[self.categories[cat_id]]
                        label_vector[class_idx] = 1.0
                    image_samples[image_path] = label_vector

        # per-class balancing via max_samples
        if max_samples:
            selected_image_paths = set()
            class_to_images = defaultdict(list)
            for img_path, label_vec in image_samples.items():
                for cls_idx in (label_vec > 0).nonzero(as_tuple=False).flatten().tolist():
                    class_to_images[cls_idx].append(img_path)
            for cls_idx, img_paths in class_to_images.items():
                chosen = random.sample(img_paths, min(max_samples, len(img_paths)))
                selected_image_paths.update(chosen)
            self.samples = [(p, image_samples[p]) for p in selected_image_paths]
        else:
            self.samples = [(p, lbl) for p, lbl in image_samples.items()]

        print(f"Loaded {len(self.samples)} images with {len(self.class_names)} classes")

    def __len__(self):
        return len(self.samples)
    
    def __getitem__(self, idx):
        img_path, label = self.samples[idx]
        try:
            image = Image.open(img_path).convert('RGB')
            return self.transform(image) if self.transform else image, label
        except:
            # Return black image on failure
            black_img = torch.zeros(3, 224, 224)
            return black_img, label


class CustomCNN(L.LightningModule):

    def __init__(self, num_classes, dropout_rate=0.3, lr=1e-3, weight_decay=1e-4, threshold=0.5, class_names=None, pos_weight=None):
        super().__init__()
        self.save_hyperparameters()

        def conv_block(in_c, out_c):
            return nn.Sequential(
                nn.Conv2d(in_c, out_c, 3, padding=1, bias=False),
                nn.BatchNorm2d(out_c),
                nn.ReLU(inplace=True)
            )
        
        def residual_block(ch):
            return nn.Sequential(
                conv_block(ch, ch),
                nn.Dropout2d(dropout_rate),
                conv_block(ch, ch)
            )
        
        self.layer1 = nn.Sequential(conv_block(3, 64), residual_block(64))
        self.layer2 = nn.Sequential(nn.MaxPool2d(2), conv_block(64, 128), residual_block(128))
        self.layer3 = nn.Sequential(nn.MaxPool2d(2), conv_block(128, 256), residual_block(256))
        self.layer4 = nn.Sequential(nn.MaxPool2d(2), conv_block(256, 512), residual_block(512))
        self.gap = nn.AdaptiveAvgPool2d(1)
        self.fc = nn.Linear(512, num_classes)

        if pos_weight is not None:
            pos_weight_tensor = torch.as_tensor(pos_weight, dtype=torch.float32)
            self.register_buffer("pos_weight_tensor", pos_weight_tensor)
            self.criterion = nn.BCEWithLogitsLoss(pos_weight=self.pos_weight_tensor)
        else:
            self.criterion = nn.BCEWithLogitsLoss()
        self.class_names = class_names if class_names is not None else [str(i) for i in range(num_classes)]
    
    def forward(self, x):
        for layer in [self.layer1, self.layer2, self.layer3, self.layer4]:
            residual = x
            x = layer(x)
            if x.shape == residual.shape:
                x = x + residual
        x = self.gap(x).flatten(1)
        return self.fc(x)

    def step(self, batch, stage):
        x, y = batch
        logits = self(x)
        loss = self.criterion(logits, y)

        probs = torch.sigmoid(logits)
        preds = (probs > self.hparams.threshold).float()

        # Micro F1 across batch and classes
        tp = (preds * y).sum()
        fp = (preds * (1 - y)).sum()
        fn = ((1 - preds) * y).sum()
        f1 = (2 * tp) / (2 * tp + fp + fn + 1e-8)
        acc = (preds == y).float().mean()

        self.log(f"{stage}_loss", loss, prog_bar=True)
        self.log(f"{stage}_acc", acc, prog_bar=True)
        self.log(f"{stage}_f1", f1, prog_bar=True)
        return loss

    def training_step(self, batch, batch_idx):
        return self.step(batch, "train")

    def validation_step(self, batch, batch_idx):
        return self.step(batch, "val")

    def test_step(self, batch, batch_idx):
        return self.step(batch, "test")

    def configure_optimizers(self):
        optimizer = torch.optim.AdamW(
            self.parameters(), 
            lr=self.hparams.lr, 
            weight_decay=self.hparams.weight_decay
        )
        scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(
            optimizer, mode="min", factor=0.5, patience=3
        )
        return {"optimizer": optimizer, "lr_scheduler": {"scheduler": scheduler, "monitor": "val_loss"}}


def create_weighted_sampler(dataset):
    """Create weighted sampler for imbalanced multi-label data"""
    # Calculate label frequencies
    label_counts = torch.zeros(len(dataset.class_names))
    for _, labels in dataset.samples:
        label_counts += labels
    
    label_weights = 1.0 / (label_counts + 1e-6) 
    
    sample_weights = []
    for _, labels in dataset.samples:
        active_labels = labels > 0
        if active_labels.sum() > 0:
            weight = (label_weights * active_labels).sum() / active_labels.sum()
        else:
            weight = 1.0
        sample_weights.append(weight.item())
    
    return WeightedRandomSampler(sample_weights, len(sample_weights), replacement=True)


def compute_positive_class_weights(dataset):
    """Compute per-class positive weights for BCEWithLogitsLoss(pos_weight).
    pos_weight[c] = (N - P_c) / (P_c + eps) where P_c is number of positive labels for class c.
    """
    num_classes = len(dataset.class_names)
    total_samples = len(dataset)
    positives = torch.zeros(num_classes)
    for _, labels in dataset.samples:
        positives += labels
    eps = 1e-6
    pos_weight = (total_samples - positives) / (positives + eps)
    return pos_weight.tolist()


def create_datasets(dataset_path, max_samples=None):
    """Create train/val/test datasets from COCO"""
    train_dataset = COCODataset(os.path.join(dataset_path, 'train2017'),
                               os.path.join(dataset_path, 'annotations', 'instances_train2017.json'),
                               get_transforms(train=True), max_samples)
    val_full = COCODataset(os.path.join(dataset_path, 'val2017'),
                          os.path.join(dataset_path, 'annotations', 'instances_val2017.json'),
                          get_transforms(train=False), max_samples // 2 if max_samples else None)
    
    val_size = len(val_full) // 2
    val_dataset, test_dataset = random_split(val_full, [val_size, len(val_full) - val_size])
    return train_dataset, val_dataset, test_dataset


def optimize_hyperparameters(train_dataset, val_dataset, num_classes, n_trials=15):
    """Optuna hyperparameter optimization with Lightning"""

    def objective(trial):
        params = {
            'lr': trial.suggest_float('lr', 1e-5, 1e-2, log=True),
            'batch_size': trial.suggest_categorical('batch_size', [8, 16, 32]),
            'dropout_rate': trial.suggest_float('dropout_rate', 0.2, 0.6),
            'weight_decay': trial.suggest_float('weight_decay', 1e-6, 1e-3, log=True)
        }

        model = CustomCNN(num_classes, dropout_rate=params['dropout_rate'], class_names=train_dataset.class_names)

        cuda = torch.cuda.is_available()
        train_loader = DataLoader(train_dataset, batch_size=params['batch_size'], shuffle=False, pin_memory=cuda,
            sampler=create_weighted_sampler(train_dataset), num_workers=2, persistent_workers=True
        )
        val_loader = DataLoader(val_dataset, batch_size=params['batch_size'], shuffle=False,
            num_workers=2, persistent_workers=True, pin_memory=cuda
        )

        trainer = L.Trainer(
            max_epochs=8, accelerator="auto", devices="auto", enable_model_summary=False,
            callbacks=[
                L.pytorch.callbacks.EarlyStopping(monitor="val_acc", patience=2, mode="max")
            ]
        )
        trainer.fit(model, train_loader, val_loader)

        # Extract final validation accuracy
        val_acc = trainer.callback_metrics.get("val_acc")
        return float(val_acc.item()) if val_acc is not None else 0.0

    print(f"Starting hyperparameter optimization with {n_trials} trials...")

    study = optuna.create_study(
        direction='maximize',
        pruner=optuna.pruners.MedianPruner(n_startup_trials=5, n_warmup_steps=2)
    )
    study.optimize(objective, n_trials=n_trials, timeout=None, n_jobs=1)

    print(f"Best validation accuracy: {study.best_value:.2f}%")
    print(f"Best hyperparameters: {study.best_params}")

    return study.best_params


def main():
    """Main training function"""
    dataset_path = './data/coco_dataset'; checkpoints_dir = 'checkpoints'
    trials = 5; epochs = 20; max_samples = 100
    
    os.makedirs(checkpoints_dir, exist_ok=True)

    required_files = [
        os.path.join(dataset_path, 'annotations', 'instances_train2017.json'),
        os.path.join(dataset_path, 'annotations', 'instances_val2017.json')
    ]
    for file_path in required_files:
        if not os.path.exists(file_path):
            print(f"Required file not found: {file_path}")
            print("Please ensure the COCO dataset is properly structured")
            return
    
    # Load datasets
    train_dataset, val_dataset, test_dataset = create_datasets(dataset_path, max_samples)
    if len(train_dataset) == 0:
        print("No training samples found!")
        return
    
    num_classes = len(train_dataset.class_names)
    print(f"Loaded {num_classes} classes, Train: {len(train_dataset)}, Val: {len(val_dataset)}")
    
    # Optimize hyperparameters (your existing function)
    best_params = optimize_hyperparameters(train_dataset, val_dataset, num_classes, trials)
    
    # Final training with Lightning
    print("Final training with best hyperparameters...")
    print(f"Parameters: {best_params}")

    cuda = torch.cuda.is_available()
    train_loader = DataLoader(train_dataset, batch_size=best_params['batch_size'], shuffle=False,
        sampler=create_weighted_sampler(train_dataset), num_workers=2, persistent_workers=True, pin_memory=cuda
    )
    val_loader = DataLoader(val_dataset, batch_size=best_params['batch_size'], shuffle=False,
        num_workers=2, persistent_workers=True, pin_memory=cuda
    )
    test_loader = DataLoader(test_dataset, batch_size=best_params['batch_size'], shuffle=False,
        num_workers=2, persistent_workers=True, pin_memory=cuda
    )

    # Compute pos_weight for class imbalance
    pos_weight = compute_positive_class_weights(train_dataset)
    model = CustomCNN(num_classes, dropout_rate=best_params['dropout_rate'], class_names=train_dataset.class_names, pos_weight=pos_weight)

    best_ckpt_cb = L.pytorch.callbacks.ModelCheckpoint(
        dirpath=checkpoints_dir,
        filename="best-{epoch:02d}-{val_f1:.4f}", monitor="val_f1",
        mode="max", save_top_k=1, save_last=True
    )

    periodic_ckpt_cb = L.pytorch.callbacks.ModelCheckpoint(
        dirpath=checkpoints_dir, filename="epoch={epoch:02d}",
        every_n_epochs=5, save_top_k=-1, save_on_train_epoch_end=True
    )

    precision = "16-mixed" if torch.cuda.is_available() else "32-true"

    trainer = L.Trainer(
        max_epochs=epochs, accelerator="auto", devices="auto", precision=precision, 
        log_every_n_steps=10, enable_model_summary=False, default_root_dir=checkpoints_dir,
        callbacks=[
            L.pytorch.callbacks.EarlyStopping(monitor="val_f1", patience=10, mode="max"),
            best_ckpt_cb,
            periodic_ckpt_cb
        ]
    )

    # Auto-resume from last checkpoint if present
    resume_ckpt = os.path.join(checkpoints_dir, 'last.ckpt')
    ckpt_path = resume_ckpt if os.path.exists(resume_ckpt) else None

    try:
        trainer.fit(model, train_loader, val_loader, ckpt_path=ckpt_path)
    except KeyboardInterrupt:
        # Save an interrupt checkpoint to allow seamless resume mid-epoch
        interrupt_path = os.path.join(checkpoints_dir, f"interrupt-{datetime.now().strftime('%Y%m%d_%H%M%S')}.ckpt")
        try:
            trainer.save_checkpoint(interrupt_path)
            print(f"Training interrupted. Checkpoint saved: {interrupt_path}")
        except Exception as e:
            print(f"Failed to save interrupt checkpoint: {e}")
        return

    # Evaluate using the best checkpoint if available
    best_ckpt_path = getattr(best_ckpt_cb, 'best_model_path', None)
    if best_ckpt_path and os.path.exists(best_ckpt_path):
        test_results = trainer.test(dataloaders=test_loader, ckpt_path=best_ckpt_path)
    else:
        test_results = trainer.test(model, dataloaders=test_loader)

    best_val_f1 = trainer.callback_metrics["val_f1"].item()
    test_acc = test_results[0]["test_acc"]

    # Calculate model size
    total_params = sum(p.numel() for p in model.parameters())

    print(f"Training completed! Val F1: {best_val_f1:.4f}, Test Acc: {test_acc:.2f}%")
    print(f"Model Parameters: {total_params:,}")
    print(f"Model Size: {total_params * 4 / 1024 / 1024:.1f} MB")
    if best_ckpt_path and os.path.exists(best_ckpt_path):
        print(f"Best checkpoint saved: {best_ckpt_path}")
    if os.path.exists(os.path.join(checkpoints_dir, 'last.ckpt')):
        print(f"Last checkpoint saved: {os.path.join(checkpoints_dir, 'last.ckpt')} ")


if __name__ == "__main__":
    main()