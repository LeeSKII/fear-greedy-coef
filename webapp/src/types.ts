export type ModelName = 'critic' | 'equal'
export type Signal = 'B' | 'S' | 'H' | 'C'
export type FactorKey = 'pos250' | 'bollz' | 'rsi6c' | 'shz10a'

export interface OverviewRow {
  code: string
  name: string
  fgi: number[]
  zone: string
  signal: Signal
  signal_label: string
  compare: number
  deviation: number
  event_pos?: number | null
  weights: Record<FactorKey, number | null> | null
}

export interface ModelData {
  dates: string[]
  rows: OverviewRow[]
}

export interface Overview {
  generated_at: string
  kline_last_date: string
  kline_source: string
  breadth_source: string
  breadth_last_date: string | null
  factor_def: Record<FactorKey, string>
  models: Record<ModelName, ModelData>
}

export interface History {
  code: string
  name: string
  dates: string[]
  open: (number | null)[]
  high: (number | null)[]
  low: (number | null)[]
  close: (number | null)[]
  ma20: (number | null)[]
  fgi_critic: number[]
  fgi_equal: number[]
  signals_critic: Signal[]
  event_pos?: number[]
  event_pos_equal?: number[]
  factors: Record<FactorKey, (number | null)[]>
  weights: Record<FactorKey, (number | null)[]>
}

export interface Breadth {
  source: string
  last_date: string | null
  dates: string[]
  etf_greed: number[]
  etf_fear: number[]
  stock_greed: number[]
  stock_fear: number[]
}

export interface EtfRow {
  code: string
  name: string
  tag: string
  fgi: number
  fgi_equal: number
  compare: number | null
  deviation: number
  zone: string
  signal: Signal
  signal_label: string
  last_date: string
  perso: PersoEntry | null
  dates: string[]
  fgi_hist: number[]
  fgi_equal_hist: number[]
  signals: Signal[]
}

// 板块性格: 全历史 Spearman(FGI_t, +20d) 分类
export type PersoClass = 'contrarian' | 'momentum' | 'neutral'
export interface PersoEntry {
  cls: PersoClass
  rho: number | null
  n: number
}
export interface PersonalityIndex {
  name: string
  n: number
  rho: number | null
  p: number | null
  threshold: number | null
  class: PersoClass
}
export interface Personality {
  generated_from: string
  method: string
  labels: Record<PersoClass, { label: string; color: string }>
  indices: Record<string, PersonalityIndex>
}

export interface EtfTagStat {
  tag: string
  count: number
  avg_fgi: number
  min_fgi: number
  max_fgi: number
  extreme_fear: number
  extreme_greed: number
}

export interface EtfExcluded {
  code: string
  name: string
  reason: string
}

export interface EtfFgi {
  generated_at: string
  kline_last_date: string
  source: string
  weights_last: Record<FactorKey, number>
  stats: {
    etf_count: number
    avg_fgi: number
    zones: Record<string, number>
    excluded: EtfExcluded[]
  }
  tags: EtfTagStat[]
  etfs: EtfRow[]
}

export const SIGNAL_META: Record<Signal, { label: string; short: string; color: string; bg: string }> = {
  B: { label: '开/买入', short: '开', color: '#e74c3c', bg: '#fdecea' },
  S: { label: '关/卖出', short: '关', color: '#27ae60', bg: '#eafaf1' },
  H: { label: '持/继续持有', short: '持', color: '#b7950b', bg: '#fdf6e3' },
  C: { label: '空/空仓观望', short: '空', color: '#7f8c8d', bg: '#f4f6f6' },
}

// 性格分类的默认文案/颜色(与 scripts/fgi_personality.py 的 LABELS 一致, data/personality.json 缺失时兜底)
export const PERSO_META: Record<PersoClass, { label: string; color: string; tip: string }> = {
  contrarian: {
    label: '反向有效', color: '#27ae60',
    tip: '10年检验: 该标的 FGI 与未来20日收益显著负相关 —— 恐慌时买入有优势, 贪婪时减仓有意义',
  },
  momentum: {
    label: '动量延续', color: '#e74c3c',
    tip: '10年检验: 该标的 FGI 与未来20日收益显著正相关 —— 恐慌常是趋势起点, 极恐日宜回避而非抄底',
  },
  neutral: { label: '中性', color: '#8494a6', tip: '10年检验: 贪恐与未来收益无显著方向性关系' },
}

export const FACTOR_LABELS: Record<FactorKey, string> = {
  pos250: '强度 · 52周位置',
  bollz: '波动带 · 布林位置',
  rsi6c: '动量 · RSI6振荡',
  shz10a: '趋势 · 波动率标准化动量',
}
