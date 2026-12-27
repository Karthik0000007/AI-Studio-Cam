/** Turns an answer code of the search into a sentence. */
import type { Answer } from './client'
import type { Text } from './i18n'

export function answerText(text: Text, { code, params }: Answer): string {
  const count = params.count ?? 0
  const objects = params.object_counts
    ? text.objectCounts(params.object_counts)
    : text.objects(params.objects ?? [])
  switch (code) {
    case 'found':
      return objects
        ? text.count('answer.found', count, { objects })
        : text.count('answer.found_by_time', count)
    case 'recap':
      return params.start && params.end
        ? text.t('answer.recap', {
            count,
            objects,
            start: text.time(params.start),
            end: text.time(params.end),
          })
        : text.t('answer.recap_all', { count, objects })
    case 'last_seen':
    case 'not_seen':
      return text.t(`answer.${code}`, {
        object: params.object ? text.object(params.object) : '',
        time: params.at ? text.time(params.at) : '',
      })
    default:
      return text.t(`answer.${code}`, { objects })
  }
}
