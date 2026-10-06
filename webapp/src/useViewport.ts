import { ref, onMounted, onBeforeUnmount } from 'vue'

// 移动端横竖屏旋转时:部分 WebView 不触发 resize,或 orientationchange 瞬间
// innerWidth 仍是旋转前的旧值 —— 因此组合 resize + orientationchange +
// visualViewport.resize 三种事件,并推迟到下一帧(+短延时兜底)再读值。
export function useViewportChange(onChange: () => void) {
  let disposed = false
  const timers: number[] = []
  const fire = () => {
    if (disposed) return
    requestAnimationFrame(onChange)
    timers.push(window.setTimeout(onChange, 150))
  }
  onMounted(() => {
    window.addEventListener('resize', fire)
    window.addEventListener('orientationchange', fire)
    window.visualViewport?.addEventListener('resize', fire)
  })
  onBeforeUnmount(() => {
    disposed = true
    timers.forEach(clearTimeout)
    window.removeEventListener('resize', fire)
    window.removeEventListener('orientationchange', fire)
    window.visualViewport?.removeEventListener('resize', fire)
  })
}

// 跟踪窗口宽度(媒体查询断点的唯一依据),旋转/缩放后总能拿到新值
export function useViewportWidth() {
  const winW = ref(typeof window === 'undefined' ? 1280 : window.innerWidth)
  useViewportChange(() => { winW.value = window.innerWidth })
  return winW
}
