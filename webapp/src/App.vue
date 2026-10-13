<script setup lang="ts">
import { ref, computed, watch } from 'vue'
import type { Overview, Breadth, History, ModelName, EtfFgi, Personality } from './types'
import { loadOverview, loadBreadth, loadHistory, loadEtfFgi, loadPersonality } from './api'
import MarketSnapshot from './components/MarketSnapshot.vue'
import MatrixPanel from './components/MatrixPanel.vue'
import IndexDetail from './components/IndexDetail.vue'
import BreadthChart from './components/BreadthChart.vue'
import IndicatorGuide from './components/IndicatorGuide.vue'

const overview = ref<Overview | null>(null)
const breadth = ref<Breadth | null>(null)
const etf = ref<EtfFgi | null>(null)
const personality = ref<Personality | null>(null)
const model = ref<ModelName>('critic')
const selectedCode = ref<string>('')
const historyMap = ref<Record<string, History>>({})
const error = ref('')

const modelData = computed(() => overview.value?.models[model.value] ?? null)
const currentHistory = computed(() =>
  selectedCode.value ? historyMap.value[selectedCode.value] ?? null : null)
const detailEl = ref<HTMLElement | null>(null)
const guideRef = ref<InstanceType<typeof IndicatorGuide>>()

Promise.all([loadOverview(), loadBreadth()])
  .then(([o, b]) => {
    overview.value = o
    breadth.value = b
    const rows = o.models[model.value].rows
    selectedCode.value = rows[0]?.code ?? ''
  })
  .catch((e: unknown) => { error.value = String(e) })

// ETF 标的数据独立加载:缺失(未跑 etf_fgi.py)不影响主视图
loadEtfFgi().then((e) => { etf.value = e }).catch(() => {})
// 板块性格(10年检验)独立加载:缺失不影响主视图
loadPersonality().then((p) => { personality.value = p }).catch(() => {})

watch(selectedCode, async (code) => {
  if (!code || historyMap.value[code]) return
  try { historyMap.value[code] = await loadHistory(code) }
  catch (e) { error.value = String(e) }
})

// 点击矩阵行后,若详情在视口外(手机上 102 行表格之下),平滑滚动过去
function selectRow(code: string) {
  selectedCode.value = code
  requestAnimationFrame(() => {
    detailEl.value?.scrollIntoView({ behavior: 'smooth', block: 'start' })
  })
}
</script>

<template>
  <div class="page-head">
    <h1>恐贪指数</h1>
    <span class="sub">Fear &amp; Greed Index · CRITIC 客观权重(零拟合参数)</span>
    <div class="seg" v-if="overview">
      <button :class="{ active: model === 'critic' }" @click="model = 'critic'">CRITIC 客观权重</button>
      <button :class="{ active: model === 'equal' }" @click="model = 'equal'">等权</button>
    </div>
    <button class="guide-btn" @click="guideRef?.expand()">指标说明</button>
  </div>

  <div v-if="error" class="card">数据加载失败:{{ error }}</div>

  <MarketSnapshot v-if="overview && breadth" :overview="overview" :breadth="breadth" :model="model" />

  <div class="card" v-if="modelData">
    <h3>贪恐矩阵 <span class="muted">(13指数 + ETF标的合并 · 点击任意行查看详情 · 标签筛选)</span></h3>
    <MatrixPanel :etf="etf" :matrix="modelData" :model="model" :selected="selectedCode"
                 :personality="personality" @select="selectRow" />
  </div>

  <div class="card" v-if="currentHistory" ref="detailEl">
    <IndexDetail :history="currentHistory" :model="model" />
  </div>

  <div class="card" v-if="breadth">
    <h3>市场宽度 <span class="muted">(全市场 ETF / 个股 贪恐家数)</span></h3>
    <BreadthChart :breadth="breadth" />
  </div>

  <IndicatorGuide ref="guideRef" />

  <div class="footer-note">
    公式:FGI = clip( Σ w·[强度(52周位置) + 波动带(布林位置) + 动量(RSI6) + 趋势(波动率标准化动量)], -100, 100 )<br />
    权重由 CRITIC 客观赋权法逐日计算(w ∝ σ × Σ(1−corr)),无未来函数 · 详见 METHODOLOGY.md · 仅供研究,不构成投资建议
  </div>
</template>
