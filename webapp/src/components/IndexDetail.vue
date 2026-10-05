<script setup lang="ts">
import { ref, onMounted, onBeforeUnmount, watch, computed } from 'vue'
import * as echarts from 'echarts'
import type { History, ModelName, FactorKey } from '../types'
import { FACTOR_LABELS, SIGNAL_META } from '../types'

const props = defineProps<{ history: History; model: ModelName }>()

const el = ref<HTMLDivElement>()
let chart: echarts.ECharts | null = null

const lastIdx = computed(() => props.history.dates.length - 1)
const fgiSeries = computed(() => (props.model === 'critic' ? props.history.fgi_critic : props.history.fgi_equal))
const latestFgi = computed(() => fgiSeries.value[lastIdx.value] ?? 0)
const compare = computed(() => {
  const i = lastIdx.value
  return i > 0 ? (fgiSeries.value[i] ?? 0) - (fgiSeries.value[i - 1] ?? 0) : 0
})
const deviation = computed(() => {
  const s = fgiSeries.value.slice(Math.max(0, lastIdx.value - 4))
  return (fgiSeries.value[lastIdx.value] ?? 0) - s.reduce((a, b) => a + b, 0) / s.length
})
const factorKeys = Object.keys(FACTOR_LABELS) as FactorKey[]
const lastFactor = (k: FactorKey) => {
  const arr = props.history.factors[k]
  const v = arr[lastIdx.value]
  return v == null ? '—' : v.toFixed(1)
}
const lastWeight = (k: FactorKey) => {
  const arr = props.history.weights[k]
  if (!arr) return null
  const v = arr[lastIdx.value]
  return v == null ? null : (v * 100).toFixed(1) + '%'
}

function render() {
  if (!el.value) return
  if (!chart) chart = echarts.init(el.value)
  const h = props.history
  const n = h.dates.length
  const dates = h.dates.map((d) => d.slice(5))
  const candle = h.dates.map((_, i) => [h.open[i], h.close[i], h.low[i], h.high[i]])
  const ma20 = h.ma20.map((v) => (v == null ? '-' : v))
  const fgi = fgiSeries.value
  const bMarks: Array<[number, number]> = []
  const sMarks: Array<[number, number]> = []
  h.signals_critic.forEach((s, i) => {
    if (s === 'B') bMarks.push([i, (fgi[i] ?? 0) + 12])
    if (s === 'S') sMarks.push([i, (fgi[i] ?? 0) - 12])
  })
  const zoomStart = Math.max(0, n - 120)

  chart.setOption({
    tooltip: { trigger: 'axis', axisPointer: { type: 'cross' } },
    axisPointer: { link: [{ xAxisIndex: 'all' }] },
    grid: [
      { left: 56, right: 16, top: 24, height: '44%' },
      { left: 56, right: 16, top: '62%', height: '28%' },
    ],
    xAxis: [
      { type: 'category', data: dates, boundaryGap: true,
        axisLine: { lineStyle: { color: '#c8d0da' } }, axisLabel: { show: false } },
      { type: 'category', gridIndex: 1, data: dates, boundaryGap: true,
        axisLine: { lineStyle: { color: '#c8d0da' } } },
    ],
    yAxis: [
      { scale: true, splitLine: { lineStyle: { color: '#eef1f5' } } },
      { gridIndex: 1, min: -100, max: 100, interval: 50,
        splitLine: { lineStyle: { color: '#eef1f5' } } },
    ],
    dataZoom: [
      { type: 'inside', xAxisIndex: [0, 1], startValue: zoomStart, endValue: n - 1 },
      { type: 'slider', xAxisIndex: [0, 1], top: '93%', height: 16, startValue: zoomStart, endValue: n - 1 },
    ],
    series: [
      {
        name: h.name, type: 'candlestick', data: candle,
        itemStyle: { color: '#e74c3c', color0: '#27ae60', borderColor: '#e74c3c', borderColor0: '#27ae60' },
      },
      { name: 'MA20', type: 'line', data: ma20, smooth: true, showSymbol: false,
        lineStyle: { color: '#7f8c8d', width: 1 } },
      {
        name: '恐贪指数', type: 'line', xAxisIndex: 1, yAxisIndex: 1, data: fgi,
        showSymbol: false, lineStyle: { color: '#c0392b', width: 1.6 },
        areaStyle: { color: 'rgba(192, 57, 43, 0.06)' },
        markLine: {
          symbol: 'none', silent: true, label: { fontSize: 10, color: '#8494a6' },
          data: [
            { yAxis: 60, lineStyle: { color: '#e74c3c', type: 'dashed', opacity: 0.5 },
              label: { formatter: '+60 极度贪婪', position: 'insideEndTop' } },
            { yAxis: -60, lineStyle: { color: '#27ae60', type: 'dashed', opacity: 0.5 },
              label: { formatter: '-60 极度恐惧', position: 'insideEndBottom' } },
            { yAxis: 20, lineStyle: { color: '#e67e22', type: 'dotted', opacity: 0.4 }, label: { show: false } },
            { yAxis: -20, lineStyle: { color: '#e67e22', type: 'dotted', opacity: 0.4 }, label: { show: false } },
            { yAxis: 0, lineStyle: { color: '#b2bec3', opacity: 0.4 }, label: { show: false } },
          ],
        },
      },
      {
        name: 'B买入', type: 'scatter', xAxisIndex: 1, yAxisIndex: 1,
        data: bMarks, symbol: 'triangle', symbolSize: 9,
        itemStyle: { color: '#e74c3c' }, tooltip: { formatter: 'B 买入/开仓' },
      },
      {
        name: 'S卖出', type: 'scatter', xAxisIndex: 1, yAxisIndex: 1,
        data: sMarks, symbol: 'path://M0,0 L10,0 L5,8 Z', symbolSize: 9,
        itemStyle: { color: '#27ae60' }, tooltip: { formatter: 'S 卖出/关闭' },
      },
    ],
  }, { notMerge: true })
}

function onResize() { chart?.resize() }
onMounted(() => {
  render()
  window.addEventListener('resize', onResize)
})
onBeforeUnmount(() => {
  window.removeEventListener('resize', onResize)
  chart?.dispose()
})
watch(() => [props.history, props.model], render)
</script>

<template>
  <div class="detail-wrap">
    <div>
      <h3 style="display: flex; align-items: baseline; gap: 8px; flex-wrap: wrap;">
        <span>{{ history.name }} <span class="muted">({{ history.code }})</span></span>
        <span :class="latestFgi >= 0 ? 'pos' : 'neg'" style="font-size: 18px;">
          {{ latestFgi.toFixed(1) }}
        </span>
        <span class="muted">
          环比 {{ compare >= 0 ? '+' : '' }}{{ compare.toFixed(1) }} ·
          乖离 {{ deviation >= 0 ? '+' : '' }}{{ deviation.toFixed(1) }}
        </span>
        <span class="muted" style="margin-left: auto; font-weight: 400; font-size: 12px;">
          信号标注基于 CRITIC 序列(B=买入 S=卖出)
        </span>
      </h3>
      <div ref="el" class="chart"></div>
    </div>
    <div class="side-panel">
      <h3 style="font-size: 14px;">当期因子与权重</h3>
      <div class="row" v-for="k in factorKeys" :key="k">
        <span class="muted">{{ FACTOR_LABELS[k] }}</span>
        <span style="text-align: right;">
          <b :class="(history.factors[k][lastIdx] ?? 0) >= 0 ? 'pos' : 'neg'">{{ lastFactor(k) }}</b>
          <div class="wbar" v-if="lastWeight(k)"><div :style="{ width: lastWeight(k) || '0%' }"></div></div>
          <div class="muted" style="font-size: 11px;" v-if="lastWeight(k)">w = {{ lastWeight(k) }}</div>
        </span>
      </div>
      <div class="muted" style="margin-top: 10px; line-height: 1.7;">
        compare = FGI 日环比<br />
        deviation = FGI − MA5(FGI)<br />
        分区阈值:±20 / ±60
      </div>
    </div>
  </div>
</template>
