<script setup lang="ts">
import { computed } from 'vue'
import type { Overview, Breadth, ModelName } from '../types'

const props = defineProps<{ overview: Overview; breadth: Breadth; model: ModelName }>()

const rows = computed(() => props.overview.models[props.model].rows)
const extremeFear = computed(() => rows.value.filter((r) => r.zone === '极度恐惧').length)
const extremeGreed = computed(() => rows.value.filter((r) => r.zone === '极度贪婪').length)
const avgFgi = computed(() =>
  Math.round(rows.value.reduce((s, r) => s + (r.fgi[r.fgi.length - 1] ?? 0), 0) / rows.value.length * 10) / 10)

const lastIdx = computed(() => Math.max(0, props.breadth.dates.length - 1))
const etfNet = computed(() => {
  const i = lastIdx.value
  const g = props.breadth.etf_greed[i] ?? 0, f = props.breadth.etf_fear[i] ?? 0
  return g + f > 0 ? Math.round((g - f) / (g + f) * 1000) / 10 : 0
})
const stockNet = computed(() => {
  const i = lastIdx.value
  const g = props.breadth.stock_greed[i] ?? 0, f = props.breadth.stock_fear[i] ?? 0
  return g + f > 0 ? Math.round((g - f) / (g + f) * 1000) / 10 : 0
})
const buySignals = computed(() => rows.value.filter((r) => r.signal === 'B').length)
const srcLabel = computed(() =>
  props.overview.kline_source === 'online' ? '行情:在线' : '行情:缓存')
</script>

<template>
  <div class="card">
    <div class="snap-grid">
      <div class="snap-item">
        <div class="k">最新交易日</div>
        <div class="v">{{ overview.kline_last_date }}</div>
      </div>
      <div class="snap-item">
        <div class="k">13指数平均恐贪</div>
        <div class="v" :class="avgFgi >= 0 ? 'pos' : 'neg'">{{ avgFgi }}</div>
      </div>
      <div class="snap-item">
        <div class="k">极度恐惧 / 极度贪婪</div>
        <div class="v"><span class="neg">{{ extremeFear }}</span> / <span class="pos">{{ extremeGreed }}</span></div>
      </div>
      <div class="snap-item">
        <div class="k">ETF 宽度净值 %</div>
        <div class="v" :class="etfNet >= 0 ? 'pos' : 'neg'">{{ etfNet }}</div>
      </div>
      <div class="snap-item">
        <div class="k">个股宽度净值 %</div>
        <div class="v" :class="stockNet >= 0 ? 'pos' : 'neg'">{{ stockNet }}</div>
      </div>
      <div class="snap-item">
        <div class="k">最新 B(买入)信号数</div>
        <div class="v">{{ buySignals }}</div>
      </div>
    </div>
    <div style="margin-top: 10px; display: flex; gap: 8px; flex-wrap: wrap;">
      <span class="chip">{{ srcLabel }}</span>
      <span class="chip">K线截止 <b>{{ overview.kline_last_date }}</b></span>
      <span class="chip">宽度:{{ overview.breadth_source }} · {{ overview.breadth_last_date }}</span>
      <span class="chip">数据生成 <b>{{ overview.generated_at }}</b></span>
      <span class="chip">更新方式:重跑 <b>python scripts/pipeline.py</b></span>
    </div>
  </div>
</template>
