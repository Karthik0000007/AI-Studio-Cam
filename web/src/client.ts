/** Calls to the local server. The types come from its schema. */
import type { components } from './schema'

type Schemas = components['schemas']
export type Answer = Schemas['Answer']
export type FrameMessage = Schemas['FrameMessage']
export type LiveMessage = FrameMessage | Schemas['StatusMessage']
export type Memory = Schemas['Memory']
export type MemoryPage = Schemas['MemoryPage']
export type Preferences = Schemas['Preferences']
export type PreferencesChange = Partial<Preferences>
export type SearchAnswer = Schemas['SearchAnswer']
export type SearchResult = Schemas['SearchResultInfo']
export type SettingsInfo = Schemas['SettingsInfo']
export type Status = Schemas['Status']
export type ComponentInfo = Schemas['ComponentInfo']
export type VoiceAnswer = Schemas['VoiceAnswer']

export class ApiError extends Error {
  constructor(readonly code: string) {
    super(code)
  }
}

type Body = object | Int16Array<ArrayBuffer>

async function request<T>(method: string, path: string, body?: Body): Promise<T> {
  const isBinary = body instanceof Int16Array
  const type = isBinary ? 'application/octet-stream' : 'application/json'
  let response: Response
  try {
    response = await fetch(`/api/v1${path}`, {
      method,
      headers: body === undefined ? {} : { 'Content-Type': type },
      body: body === undefined ? null : isBinary ? body : JSON.stringify(body),
    })
  } catch {
    throw new ApiError('unreachable')
  }
  if (!response.ok) {
    const problem = (await response.json().catch(() => ({}))) as { code?: string }
    throw new ApiError(problem.code ?? 'internal_error')
  }
  return (response.status === 204 ? undefined : await response.json()) as T
}

export const api = {
  session: (action: 'start' | 'pause' | 'stop') => request<Status>('POST', `/session/${action}`),
  snapshot: () => request<Memory>('POST', '/snapshots'),
  memories: (cursor: string | null) =>
    request<MemoryPage>('GET', `/memories${cursor ? `?cursor=${encodeURIComponent(cursor)}` : ''}`),
  deleteMemory: (id: string) => request<void>('DELETE', `/memories/${encodeURIComponent(id)}`),
  deleteAll: () => request<void>('DELETE', '/memories', { confirm: 'DELETE' }),
  search: (text: string) => request<SearchAnswer>('POST', '/search', { text }),
  voice: (recording: Int16Array<ArrayBuffer>, language: Preferences['locale']) =>
    request<VoiceAnswer>('POST', `/voice?language=${language}`, recording),
  settings: () => request<SettingsInfo>('GET', '/settings'),
  changeSettings: (change: PreferencesChange) =>
    request<SettingsInfo>('PATCH', '/settings', change),
}
