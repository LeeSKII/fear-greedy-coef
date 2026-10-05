import type { Overview, Breadth, History, EtfFgi } from './types'

async function get<T>(path: string): Promise<T> {
  const res = await fetch(path)
  if (!res.ok) throw new Error(`加载失败 ${path}: HTTP ${res.status}`)
  return res.json() as Promise<T>
}

export const loadOverview = () => get<Overview>('data/overview.json')
export const loadBreadth = () => get<Breadth>('data/breadth.json')
export const loadHistory = (code: string) =>
  get<History>(`data/history/${code.replace('.', '_')}.json`)
export const loadEtfFgi = () => get<EtfFgi>('data/etf_fgi.json')
