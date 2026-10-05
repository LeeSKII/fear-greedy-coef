<script setup lang="ts">
import { ref, computed, onMounted, onBeforeUnmount } from 'vue'
import type { EtfFgi, EtfRow, ModelName } from '../types'
import { SIGNAL_META } from '../types'

const props = defineProps<{ data: EtfFgi; model: ModelName }>()
const activeTag = ref('全部')

// 小屏只展示最近几日热力,避免横向挤压(保留 overflow-x 兜底)
const winW = ref(typeof window === 'undefined' ? 1280 : window.innerWidth)
const onResize = () => { winW.value = window.innerWidth }
onMounted(() => window.addEventListener('resize', onResize))
onBeforeUnmount(() => window.removeEventListener('resize', onResize))
const maxCols = computed(() =>
  winW.value < 480 ? 6 : winW.value < 768 ? 10 : winW.value < 1100 ? 11 : 13)

const fgiNow = (e: EtfRow) => (props.model === 'critic' ? e.fgi : e.fgi_equal)
const fgiHist = (e: EtfRow) => (props.model === 'critic' ? e.fgi_hist : e.fgi_equal_hist)
const visHist = (e: EtfRow) => fgiHist(e).slice(-maxCols.value)
const visDates = computed(() => (props.data.etfs[0]?.dates ?? []).slice(-maxCols.value))

function cellColor(v: number): { background: string; color: string } {
  const a = Math.min(Math.abs(v), 100) / 100 * 0.82 + 0.08
  const bg = v >= 0 ? `rgba(231, 76, 60, ${a.toFixed(2)})` : `rgba(39, 174, 96, ${a.toFixed(2)})`
  const fg = Math.abs(v) > 45 ? '#fff' : 'rgba(0,0,0,0.75)'
  return { background: bg, color: fg }
}
const fmt = (v: number) => (v > 0 ? '+' : '') + v.toFixed(0)
function zoneOf(v: number): string {
  return v >= 60 ? '极度贪婪' : v >= 20 ? '贪婪' : v > -20 ? '中性' : v > -60 ? '恐惧' : '极度恐惧'
}
function tagAvgColor(v: number): string {
  return v >= 20 ? '#e74c3c' : v > -20 ? '#8494a6' : '#27ae60'
}

const rows = computed(() => {
  const list = props.data.etfs.filter((e) => activeTag.value === '全部' || e.tag === activeTag.value)
  return [...list].sort((a, b) => fgiNow(a) - fgiNow(b))   // 最恐慌在前
})
const excludedTip = computed(() =>
  props.data.source + (props.data.stats.excluded.length
    ? ' | 排除: ' + props.data.stats.excluded.map((e) => `${e.code} ${e.reason}`).join('; ')
    : ''))
</script>

<template>
  <div>
    <div class="etf-stats">
      <span class="chip">标的 <b>{{ data.stats.etf_count }}</b> 只</span>
      <span class="chip">平均FGI <b :class="data.stats.avg_fgi >= 0 ? 'pos' : 'neg'">{{
        data.stats.avg_fgi.toFixed(1) }}</b></span>
      <span class="chip">极度恐惧 <b class="neg">{{ data.stats.zones['极度恐惧'] ?? 0 }}</b></span>
      <span class="chip">极度贪婪 <b class="pos">{{ data.stats.zones['极度贪婪'] ?? 0 }}</b></span>
      <span class="chip">K线截止 <b>{{ data.kline_last_date }}</b></span>
      <span class="chip" :title="excludedTip">数据源 etf-coef</span>
    </div>

    <div class="tag-chips">
      <button class="tag-chip" :class="{ active: activeTag === '全部' }" @click="activeTag = '全部'">
        全部 <span class="cnt">{{ data.stats.etf_count }}</span>
      </button>
      <button v-for="t in data.tags" :key="t.tag" class="tag-chip"
              :class="{ active: activeTag === t.tag }" @click="activeTag = t.tag"
              :title="`${t.tag} · ${t.count}只 · 均值${t.avg_fgi} · 极值[${t.min_fgi}, ${t.max_fgi}] · 极度恐惧${t.extreme_fear} / 极度贪婪${t.extreme_greed}`">
        {{ t.tag }} <span class="cnt">{{ t.count }}</span>
        <b :style="{ color: tagAvgColor(t.avg_fgi) }">{{ t.avg_fgi > 0 ? '+' : '' }}{{ t.avg_fgi }}</b>
      </button>
    </div>

    <div style="overflow-x: auto;">
      <table class="matrix etf-table">
        <thead>
          <tr>
            <th class="name">ETF</th>
            <th>标签</th>
            <th v-for="d in visDates" :key="d">{{ d.slice(5) }}</th>
            <th>FGI</th>
            <th>环比</th>
            <th>分区</th>
            <th>信号</th>
          </tr>
        </thead>
        <tbody>
          <tr v-for="e in rows" :key="e.code">
            <td class="name"><b>{{ e.name }}</b> <span class="muted">{{ e.code }}</span></td>
            <td class="muted">{{ e.tag }}</td>
            <td v-for="(v, i) in visHist(e)" :key="i">
              <span class="cell" :style="cellColor(v)">{{ fmt(v) }}</span>
            </td>
            <td class="fgi-v" :class="fgiNow(e) >= 0 ? 'pos' : 'neg'">{{ fgiNow(e).toFixed(1) }}</td>
            <td :class="(e.compare ?? 0) >= 0 ? 'pos' : 'neg'">{{
              (e.compare ?? 0) > 0 ? '+' : '' }}{{ (e.compare ?? 0).toFixed(0) }}</td>
            <td class="muted">{{ zoneOf(fgiNow(e)) }}</td>
            <td><span class="badge" :style="{ background: SIGNAL_META[e.signal].color }"
                      :title="e.signal_label">{{ SIGNAL_META[e.signal].short }}</span></td>
          </tr>
        </tbody>
      </table>
    </div>

    <p class="muted" style="margin: 10px 0 0;">
      排序:最恐慌在前 · 热力为近 {{ visDates.length }} 个交易日 {{ model === 'critic' ? 'CRITIC' : '等权' }}模型 FGI ·
      权重与13指数主模型同一套(同一公式,新标的),ETF 与指数贪恐值可直接对比 · 信号=重建状态机(悬停标签看聚合明细)
    </p>
  </div>
</template>
