<script setup lang="ts">
import { ref, computed } from 'vue'
import type { EtfFgi, ModelData, ModelName, Signal, PersoClass, PersoEntry, Personality } from '../types'
import { SIGNAL_META, PERSO_META } from '../types'
import { useViewportWidth } from '../useViewport'

// 合并矩阵:13指数(overview)+ ETF标的(etf_fgi;与指数同基准的重复ETF已在数据层剔除)
const props = defineProps<{ etf: EtfFgi | null; matrix: ModelData; model: ModelName; selected: string; personality: Personality | null }>()
const emit = defineEmits<{ (e: 'select', code: string): void }>()

const activeTag = ref('全部')

// 小屏只展示最近几日热力,避免横向挤压(保留 overflow-x 兜底);旋转后自动重算
const winW = useViewportWidth()
const maxCols = computed(() =>
  winW.value < 480 ? 6 : winW.value < 768 ? 10 : winW.value < 1100 ? 11 : 13)

interface Row {
  kind: 'index' | 'etf'
  code: string
  name: string
  tag: string
  fgi: number
  compare: number | null
  signal: Signal
  signalLabel: string
  dateMap: Record<string, number>
  perso: PersoEntry | null
}

// 性格角标文案: 指数走 personality.json(10年全窗口), ETF 走 etf_fgi.json 的 perso 字段
function persoTip(cls: PersoClass, rho: number | null, n: number): string {
  const base = PERSO_META[cls].tip
  const stat = rho != null ? ` · ρ=${rho > 0 ? '+' : ''}${rho.toFixed(2)} (n=${n})` : ''
  return base + stat
}

const rows = computed<Row[]>(() => {
  const idx: Row[] = props.matrix.rows.map((r) => {
    const m: Record<string, number> = {}
    props.matrix.dates.forEach((d, i) => { if (r.fgi[i] != null) m[d] = r.fgi[i] })
    const pi = props.personality?.indices[r.code] ?? null
    const perso: PersoEntry | null = pi ? { cls: pi.class, rho: pi.rho, n: pi.n } : null
    return {
      kind: 'index', code: r.code, name: r.name, tag: '指数',
      fgi: r.fgi[r.fgi.length - 1] ?? 0, compare: r.compare,
      signal: r.signal, signalLabel: r.signal_label, dateMap: m, perso,
    }
  })
  const etfs: Row[] = (props.etf?.etfs ?? []).map((e) => {
    const hist = props.model === 'critic' ? e.fgi_hist : e.fgi_equal_hist
    const now = props.model === 'critic' ? e.fgi : e.fgi_equal
    const m: Record<string, number> = {}
    e.dates.forEach((d, i) => { if (hist[i] != null) m[d] = hist[i] })
    return {
      kind: 'etf', code: e.code, name: e.name, tag: e.tag,
      fgi: now, compare: e.compare,
      signal: e.signal, signalLabel: e.signal_label, dateMap: m,
      perso: e.perso ?? null,
    }
  })
  return [...idx, ...etfs].sort((a, b) => a.fgi - b.fgi)   // 最恐慌在前
})

// 列顺序:最新交易日在最前(紧贴冻结的标的列),向左滚动看更早
const headerDates = computed(() => props.matrix.dates.slice(-maxCols.value).reverse())
// FGI 列 = 最新交易日值,表头直接标注日期,避免与热力区混淆
const latestDate = computed(() => props.matrix.dates[props.matrix.dates.length - 1] ?? '')
const latestDateShort = computed(() => latestDate.value.slice(5))
const shown = computed(() =>
  rows.value.filter((r) => activeTag.value === '全部' || r.tag === activeTag.value))

// 移动端(<768px)列序:标的|FGI|环比|分区|信号|热力(去掉与FGI重复的最新日)
// 桌面端:标的|标签|热力|FGI|环比|分区|信号
const mobile = computed(() => winW.value < 768)
const cols = computed(() => {
  const dates = headerDates.value.map((d) => ({ id: d, type: 'date' as const, label: d.slice(5), fgiLabel: false }))
  const tail = [
    { id: 'fgi', type: 'fgi' as const, label: 'FGI', fgiLabel: true },
    { id: 'cmp', type: 'cmp' as const, label: '环比' },
    { id: 'zone', type: 'zone' as const, label: '分区' },
    { id: 'sig', type: 'sig' as const, label: '信号' },
  ]
  return mobile.value ? [...tail, ...dates.slice(1)] : [...dates, ...tail]
})
const heatDays = computed(() => (mobile.value ? headerDates.value.length - 1 : headerDates.value.length))

const tagStats = computed(() => {
  const g = new Map<string, { count: number; sum: number }>()
  for (const r of rows.value) {
    const t = g.get(r.tag) ?? { count: 0, sum: 0 }
    t.count++; t.sum += r.fgi; g.set(r.tag, t)
  }
  return [...g.entries()]
    .map(([tag, { count, sum }]) => ({ tag, count, avg: sum / count }))
    .sort((a, b) => a.avg - b.avg)
})

// 选标签:筛选该组并把详情切到组内第一个标的(表已按FGI升序,第一个=最恐慌)
function pickTag(tag: string) {
  activeTag.value = tag
  const first = rows.value.find((r) => tag === '全部' || r.tag === tag)
  if (first) emit('select', first.code)
}

const stats = computed(() => {
  const all = rows.value
  return {
    indexCount: all.filter((r) => r.kind === 'index').length,
    etfCount: all.filter((r) => r.kind === 'etf').length,
    avg: all.reduce((s, r) => s + r.fgi, 0) / (all.length || 1),
    extremeFear: all.filter((r) => r.fgi <= -60).length,
    extremeGreed: all.filter((r) => r.fgi >= 60).length,
    persoCount: {
      contrarian: all.filter((r) => r.perso?.cls === 'contrarian').length,
      momentum: all.filter((r) => r.perso?.cls === 'momentum').length,
    },
  }
})

function cellColor(v: number | undefined): { background: string; color: string } {
  const x = v ?? 0
  const a = Math.min(Math.abs(x), 100) / 100 * 0.82 + 0.08
  const bg = x >= 0 ? `rgba(231, 76, 60, ${a.toFixed(2)})` : `rgba(39, 174, 96, ${a.toFixed(2)})`
  const fg = Math.abs(x) > 45 ? '#fff' : 'rgba(0,0,0,0.75)'
  return { background: bg, color: fg }
}
const fmt = (v: number) => (v > 0 ? '+' : '') + v.toFixed(0)
function zoneOf(v: number): string {
  return v >= 60 ? '极度贪婪' : v >= 20 ? '贪婪' : v > -20 ? '中性' : v > -60 ? '恐惧' : '极度恐惧'
}
function tagAvgColor(v: number): string {
  return v >= 20 ? '#e74c3c' : v > -20 ? '#8494a6' : '#27ae60'
}
</script>

<template>
  <div>
    <div class="etf-stats">
      <span class="chip">指数 <b>{{ stats.indexCount }}</b></span>
      <span class="chip">ETF <b>{{ stats.etfCount }}</b> 只</span>
      <span class="chip">平均FGI <b :class="stats.avg >= 0 ? 'pos' : 'neg'">{{
        stats.avg.toFixed(1) }}</b></span>
      <span class="chip">极度恐惧 <b class="neg">{{ stats.extremeFear }}</b></span>
      <span class="chip">极度贪婪 <b class="pos">{{ stats.extremeGreed }}</b></span>
      <span class="chip perso-legend"
            :title="PERSO_META.contrarian.tip">
        <i class="perso-dot" :style="{ background: PERSO_META.contrarian.color }"></i>反向 <b>{{ stats.persoCount.contrarian }}</b>
      </span>
      <span class="chip perso-legend"
            :title="PERSO_META.momentum.tip">
        <i class="perso-dot" :style="{ background: PERSO_META.momentum.color }"></i>动量 <b>{{ stats.persoCount.momentum }}</b>
      </span>
    </div>

    <div class="tag-chips">
      <button class="tag-chip" :class="{ active: activeTag === '全部' }" @click="pickTag('全部')">
        全部 <span class="cnt">{{ rows.length }}</span>
      </button>
      <button v-for="t in tagStats" :key="t.tag" class="tag-chip"
              :class="{ active: activeTag === t.tag }" @click="pickTag(t.tag)"
              :title="`${t.tag} · ${t.count}只 · 均值${t.avg.toFixed(1)}`">
        {{ t.tag }} <span class="cnt">{{ t.count }}</span>
        <b :style="{ color: tagAvgColor(t.avg) }">{{ t.avg > 0 ? '+' : '' }}{{ t.avg.toFixed(0) }}</b>
      </button>
    </div>

    <div style="overflow-x: auto;">
      <table class="matrix etf-table">
        <thead>
          <tr>
            <th class="name">标的</th>
            <th v-if="!mobile">标签</th>
            <th v-for="c in cols" :key="c.id">
              <template v-if="c.fgiLabel">FGI<br><small class="muted">{{ latestDateShort }}</small></template>
              <template v-else>{{ c.label }}</template>
            </th>
          </tr>
        </thead>
        <tbody>
          <tr v-for="r in shown" :key="r.kind + r.code"
              :class="{ selected: r.code === selected }"
              @click="emit('select', r.code)">
            <td class="name">
              <i v-if="r.perso && r.perso.cls !== 'neutral'" class="perso-dot"
                 :style="{ background: PERSO_META[r.perso.cls].color }"
                 :title="persoTip(r.perso.cls, r.perso.rho, r.perso.n)"></i>
              <b>{{ r.name }}</b> <span class="muted">{{ r.code }}</span>
            </td>
            <td v-if="!mobile" class="tag-cell" :class="r.kind === 'index' ? 'idx-tag' : 'muted'"
                :title="`筛选标签「${r.tag}」并查看该组第一个标的`"
                @click.stop="pickTag(r.tag)">{{ r.tag }}</td>
            <td v-for="c in cols" :key="c.id">
              <span v-if="c.type === 'date' && r.dateMap[c.id] !== undefined" class="cell"
                    :style="cellColor(r.dateMap[c.id])">{{ fmt(r.dateMap[c.id]) }}</span>
              <span v-else-if="c.type === 'fgi'" class="fgi-v" :class="r.fgi >= 0 ? 'pos' : 'neg'"
                    :title="`FGI 最新(${latestDate})`">{{ r.fgi.toFixed(1) }}</span>
              <span v-else-if="c.type === 'cmp'" :class="(r.compare ?? 0) >= 0 ? 'pos' : 'neg'">{{
                (r.compare ?? 0) > 0 ? '+' : '' }}{{ (r.compare ?? 0).toFixed(0) }}</span>
              <span v-else-if="c.type === 'zone'" class="muted">{{ zoneOf(r.fgi) }}</span>
              <span v-else class="badge" :style="{ background: SIGNAL_META[r.signal].color }"
                    :title="r.signalLabel">{{ SIGNAL_META[r.signal].short }}</span>
            </td>
          </tr>
        </tbody>
      </table>
    </div>

    <p class="muted" style="margin: 10px 0 0;">
      排序:最恐慌在前 · 热力为近 {{ heatDays }} 个交易日(最新在最左){{ model === 'critic' ? 'CRITIC' : '等权' }}模型 FGI ·
      点击任意行查看 K线+贪恐曲线 详情{{ mobile ? '' : ',点击行首标签筛选该组' }} · 与13指数同基准的重复ETF已删除
    </p>
  </div>
</template>
