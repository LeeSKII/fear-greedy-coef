import type { Overview, Breadth, History, EtfFgi, Personality } from './types'

async function get<T>(path: string): Promise<T> {
  const res = await fetch(path)
  if (!res.ok) throw new Error(`加载失败 ${path}: HTTP ${res.status}`)
  return res.json() as Promise<T>
}

export const loadOverview = () => get<Overview>('data/overview.json')
export const loadBreadth = () => get<Breadth>('data/breadth.json')
// 指数代码含"."(000300.SH)走 history/,6位数字 ETF 代码走 etf_history/
export const loadHistory = (code: string) =>
  get<History>(/^\d{6}$/.test(code)
    ? `data/etf_history/${code}.json`
    : `data/history/${code.replace('.', '_')}.json`)
export const loadEtfFgi = () => get<EtfFgi>('data/etf_fgi.json')
// 板块性格(10年检验); 缺失(未跑 fgi_personality.py)不影响主视图
export const loadPersonality = () => get<Personality>('data/personality.json')
