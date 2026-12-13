export const CLASS_COLORS = {
  crazing: '#ef4444',
  inclusion: '#38bdf8',
  patches: '#22c55e',
  pitted_surface: '#eab308',
  'rolled-in_scale': '#c084fc',
  scratches: '#fb923c',
}

export const NOVEL_DEFECT_COLOR = '#f472b6'

export function getClassColor(className) {
  return CLASS_COLORS[className] || '#94a3b8'
}

export function formatBbox(box) {
  return `[${box.map((v) => Number(v).toFixed(1)).join(', ')}]`
}
