import { useCallback, useEffect, useState, type FormEvent } from 'react'
import { answerText } from '../answer'
import { useApp } from '../app-context'
import { api, type Memory, type SearchAnswer, type SearchResult } from '../client'
import { Dialog } from '../components/Dialog'

export function MemoriesView() {
  const { text, attempt } = useApp()
  const [memories, setMemories] = useState<Memory[] | null>(null)
  const [cursor, setCursor] = useState<string | null>(null)
  const [answer, setAnswer] = useState<SearchAnswer | null>(null)
  const [question, setQuestion] = useState('')
  const [open, setOpen] = useState<Memory | null>(null)
  const { t } = text

  const load = useCallback(
    (from: string | null) =>
      attempt(async () => {
        const page = await api.memories(from)
        setMemories((old) => (from && old ? [...old, ...page.items] : page.items))
        setCursor(page.next_cursor)
      }),
    [attempt],
  )
  useEffect(() => void load(null), [load])

  const search = (event: FormEvent) => {
    event.preventDefault()
    if (question.trim()) void attempt(async () => setAnswer(await api.search(question)))
  }
  const showAll = () => {
    setAnswer(null)
    setQuestion('')
    void load(null)
  }
  const forget = (id: string) => {
    setOpen(null)
    setMemories((old) => old?.filter((memory) => memory.id !== id) ?? null)
    setAnswer(
      (old) => old && { ...old, results: old.results.filter((found) => found.memory.id !== id) },
    )
  }
  return (
    <>
      <h1>{t('memories.title')}</h1>
      <form className="search" role="search" onSubmit={search}>
        <input
          type="search"
          value={question}
          maxLength={500}
          onChange={(event) => setQuestion(event.target.value)}
          aria-label={t('memories.search_label')}
          placeholder={t('memories.search_placeholder')}
        />
        <button className="primary">{t('memories.search')}</button>
      </form>
      {answer ? (
        <section>
          <p className="answer" role="status">
            {answerText(text, answer.answer)}
          </p>
          <button onClick={showAll}>{t('memories.show_all')}</button>
          {answer.results.length ? (
            <ul className="grid">
              {answer.results.map((found) => (
                <Card key={found.memory.id} memory={found.memory} found={found} onOpen={setOpen} />
              ))}
            </ul>
          ) : (
            <p className="empty">{t('memories.no_results')}</p>
          )}
        </section>
      ) : (
        memories && <AllMemories memories={memories} onOpen={setOpen} />
      )}
      {!answer && cursor && <button onClick={() => void load(cursor)}>{t('memories.more')}</button>}
      {open && <Details memory={open} onClose={() => setOpen(null)} onDeleted={forget} />}
    </>
  )
}

function AllMemories(props: { memories: Memory[]; onOpen: (memory: Memory) => void }) {
  const { text, settings } = useApp()
  if (!props.memories.length) {
    return (
      <div className="empty">
        <h2>{text.t('memories.empty_title')}</h2>
        <p>
          {settings.preferences.memory_enabled
            ? text.t('memories.empty_saving_on')
            : text.t('memories.empty_saving_off')}
        </p>
      </div>
    )
  }
  const days = Map.groupBy(props.memories, (memory) => text.day(memory.captured_at))
  return [...days].map(([day, memories]) => (
    <section key={day}>
      <h2>{day}</h2>
      <ul className="grid">
        {memories.map((memory) => (
          <Card key={memory.id} memory={memory} onOpen={props.onOpen} />
        ))}
      </ul>
    </section>
  ))
}

function useDescription(memory: Memory): string {
  const { text } = useApp()
  return memory.detections.length
    ? text.objects(memory.detections.map((found) => found.class_name))
    : text.t('memories.no_objects')
}

interface CardProps {
  memory: Memory
  found?: SearchResult
  onOpen: (memory: Memory) => void
}

function Card({ memory, found, onOpen }: CardProps) {
  const { text } = useApp()
  const objects = useDescription(memory)
  const time = found ? text.time(memory.captured_at) : text.clock(memory.captured_at)
  return (
    <li>
      <button
        className="card"
        onClick={() => onOpen(memory)}
        aria-label={text.t('memories.open', { time: text.time(memory.captured_at), objects })}
      >
        <img
          src={memory.image_url}
          alt=""
          loading="lazy"
          width={memory.width}
          height={memory.height}
        />
        <span className="time">{time}</span>
        <span className="objects">{objects}</span>
        {found && (
          <span className="match" data-match={found.match_type}>
            {text.named('match', found.match_type)}
          </span>
        )}
        {found?.is_weak && <span className="weak">{text.t('memories.weak')}</span>}
      </button>
    </li>
  )
}

interface DetailsProps {
  memory: Memory
  onClose: () => void
  onDeleted: (id: string) => void
}

function Details({ memory, onClose, onDeleted }: DetailsProps) {
  const { text, attempt } = useApp()
  const [asking, setAsking] = useState(false)
  const objects = useDescription(memory)
  const time = text.time(memory.captured_at)
  const { t } = text

  const remove = async () => {
    if (await attempt(() => api.deleteMemory(memory.id))) onDeleted(memory.id)
    else onClose()
  }
  return (
    <Dialog
      wide
      title={time}
      onClose={onClose}
      actions={
        asking ? (
          <>
            <p>{t('memory.delete_question')}</p>
            <button onClick={() => setAsking(false)}>{t('common.cancel')}</button>
            <button className="danger" onClick={() => void remove()}>
              {t('memory.delete_confirm')}
            </button>
          </>
        ) : (
          <>
            <button onClick={() => setAsking(true)}>{t('memory.delete')}</button>
            <button className="primary" onClick={onClose}>
              {t('common.close')}
            </button>
          </>
        )
      }
    >
      <img
        src={memory.image_url}
        alt={t('memories.picture', { time, objects })}
        width={memory.width}
        height={memory.height}
      />
      <dl>
        <dt>{t('memory.objects')}</dt>
        <dd>{objects}</dd>
        <dt>{t('memory.why')}</dt>
        <dd>{text.named('reason', memory.reason)}</dd>
        <dt>{t('memory.faces')}</dt>
        <dd>{memory.faces_masked}</dd>
      </dl>
    </Dialog>
  )
}
