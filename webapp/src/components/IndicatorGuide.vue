<script setup lang="ts">
import { ref, nextTick } from 'vue'

const open = ref(false)
const root = ref<HTMLElement>()

// 供页头按钮调用:展开并滚动到此(等DOM更新后目标高度才正确;部分webview平滑滚动失效,用即时跳转)
function expand() {
  open.value = true
  nextTick(() => root.value?.scrollIntoView({ block: 'start' }))
}
defineExpose({ expand })

const signals = [
  { k: 'B 开/买入(建仓、加仓)', c: '#e74c3c',
    d: '空仓态下出现即动手,两个触发任一:① 深度恐惧后动能回升——FGI≤−75 且 compare>0 且回升明显(左侧区域内的右侧确认,不接飞刀);② 强势上穿——deviation≥20 且 compare>0(右侧追入)。' },
  { k: 'S 关/卖出(减仓、清仓)', c: '#27ae60',
    d: '持有中出现即离场:compare≤−3.85(单日急跌)或 deviation≤−7.4(短线乖离过大回落),先出后看。' },
  { k: 'H 持/继续持有', c: '#b7950b',
    d: '持有态默认动作;极度贪婪区(FGI≥60)容忍回调,不因单日波动被震出局。' },
  { k: 'C 空/空仓观望', c: '#7f8c8d',
    d: '空仓态且无 B 触发——包括深度恐惧中:恐慌够深但拐点未现,继续等,不抄底。' },
]

const positions = [
  { z: '≤−60 极度恐惧', c: '#1e8449',
    d: '左侧分批布局区:用小步慢走的方式逐步建仓(如定投/网格),但每笔加仓尽量等 B 信号确认,不满仓接。' },
  { z: '−60~−20 恐惧', c: '#27ae60',
    d: '观察区:已有仓位者持有等反弹确认;新仓等 B 触发,不做预测性抄底。' },
  { z: '±20 中性', c: '#8494a6',
    d: '执行区:严格按 H/S/C/B 信号操作,不额外加减仓位。' },
  { z: '+20~+60 贪婪', c: '#e74c3c',
    d: '持有区:让利润奔跑,可设移动止盈;不加新仓。' },
  { z: '≥+60 极度贪婪', c: '#c0392b',
    d: '止盈区:不因回调卖出(信号未触发不离场),但开始分批兑现、收紧止损,权益仓位上限逐步下调。' },
]
</script>

<template>
  <div ref="root" class="card guide">
    <h3 class="guide-head" @click="open = !open">
      指标说明
      <span class="muted">如何用它做买卖决策与仓位管理</span>
      <b class="guide-arrow">{{ open ? '收起 ▲' : '展开 ▼' }}</b>
    </h3>

    <div v-show="open" class="guide-body">
      <p class="muted" style="margin-top:2px">
        记号:compare = FGI 日环比(今天−昨天);deviation = FGI 对自身5日均线的乖离。
        两者在矩阵中即"环比 / 乖离"两列。
      </p>

      <h4>一、买卖信号(何时动手)</h4>
      <table class="guide-table">
        <tbody>
          <tr v-for="s in signals" :key="s.k">
            <td class="nowrap"><span class="badge" :style="{ background: s.c }">{{ s.k[0] }}</span>
                <b style="margin-left:6px">{{ s.k.slice(2) }}</b></td>
            <td class="left">{{ s.d }}</td>
          </tr>
        </tbody>
      </table>

      <h4>二、分区对应的仓位参考(示例框架,自行调整)</h4>
      <table class="guide-table">
        <tbody>
          <tr v-for="p in positions" :key="p.z">
            <td class="nowrap"><span class="zone-chip" :style="{ background: p.c }">{{ p.z }}</span></td>
            <td class="left">{{ p.d }}</td>
          </tr>
        </tbody>
      </table>

      <h4>三、市场宽度做仓位总闸</h4>
      <p>
        宽度净值(ETF/个股)极端负值 = 系统性恐慌,整体权益仓位上限应主动下调,宁可错过;
        宽度从深坑<b>拐头并站上 0 轴</b>(贪婪家数重新超过恐慌家数)再恢复仓位——宽度拐点比单标的 FGI 晚,
        用它做确认项。两宽背离(一深一浅)= 风格切换而非系统性风险,仓位不必大动,
        把持仓往强侧结构(看矩阵标签组)倾斜即可。
      </p>

      <h4>四、纪律</h4>
      <p>
        ① 信号做<b>仓位调节器</b>,不做全进全出开关——纯择时在牛市样本跑输买入持有;
        ② 恐惧中不预测底部,只等 B;<br />
        ③ 极度贪婪中不被震出局,只按 S 离场;
        ④ 同一天多标的同时触发时,优先选 FGI 更低(更恐慌)或标签组更强的。
      </p>
    </div>
  </div>
</template>
