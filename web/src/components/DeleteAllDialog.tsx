import { useApp } from '../app-context'
import { api } from '../client'
import { Dialog } from './Dialog'

/** The only way to delete everything. Voice can open it, but not confirm it. */
export function DeleteAllDialog(props: { onClose: () => void; onDeleted: () => void }) {
  const { text, attempt } = useApp()
  const { t } = text
  const confirm = async () => {
    props.onClose()
    if (await attempt(api.deleteAll)) props.onDeleted()
  }
  return (
    <Dialog
      title={t('settings.delete_all_title')}
      onClose={props.onClose}
      actions={
        <>
          <button onClick={props.onClose}>{t('common.cancel')}</button>
          <button className="danger" onClick={() => void confirm()}>
            {t('settings.delete_all_confirm')}
          </button>
        </>
      }
    >
      <p>{t('settings.delete_all_text')}</p>
    </Dialog>
  )
}
