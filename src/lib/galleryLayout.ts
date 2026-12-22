export type LayoutMode = "grid" | "masonry" | "single";

export const GAP = 12;
const BAND = 800;
const SINGLE_MAX_WIDTH = 640;

export interface GridLayout {
    xs: Float32Array;
    ys: Float32Array;
    ws: Float32Array;
    hs: Float32Array;
    totalHeight: number;
    maxHeight: number;
    bands: Map<number, number[]>;
}

export function minColumnWidth(viewportWidth: number): number {
    if (viewportWidth <= 480) return 110;
    if (viewportWidth <= 680) return 140;
    return 200;
}

export function computeLayout(
    count: number,
    ratioAt: (index: number) => number,
    width: number,
    mode: LayoutMode,
    minCol: number,
): GridLayout {
    const xs = new Float32Array(count);
    const ys = new Float32Array(count);
    const ws = new Float32Array(count);
    const hs = new Float32Array(count);
    const bands = new Map<number, number[]>();
    let totalHeight = 0;
    let maxHeight = 0;

    if (count === 0 || width <= 0) {
        return {xs, ys, ws, hs, totalHeight, maxHeight, bands};
    }

    if (mode === "masonry") {
        const cols = Math.max(1, Math.floor((width + GAP) / (minCol + GAP)));
        const colWidth = (width - GAP * (cols - 1)) / cols;
        const colHeights = new Float64Array(cols);

        for (let i = 0; i < count; i++) {
            let c = 0;
            for (let k = 1; k < cols; k++) {
                if (colHeights[k] < colHeights[c]) c = k;
            }
            const h = colWidth / (ratioAt(i) || 1);
            xs[i] = c * (colWidth + GAP);
            ys[i] = colHeights[c];
            ws[i] = colWidth;
            hs[i] = h;
            colHeights[c] += h + GAP;
            if (h > maxHeight) maxHeight = h;
        }

        let tallest = 0;
        for (let k = 0; k < cols; k++) tallest = Math.max(tallest, colHeights[k]);
        totalHeight = Math.max(0, tallest - GAP);
    } else {
        const single = mode === "single";
        const cols = single ? 1 : Math.max(1, Math.floor((width + GAP) / (minCol + GAP)));
        const available = single ? Math.min(SINGLE_MAX_WIDTH, width) : width;
        const originX = (width - available) / 2;
        const cell = (available - GAP * (cols - 1)) / cols;

        for (let i = 0; i < count; i++) {
            const row = Math.floor(i / cols);
            const col = i % cols;
            xs[i] = originX + col * (cell + GAP);
            ys[i] = row * (cell + GAP);
            ws[i] = cell;
            hs[i] = cell;
        }

        const rows = Math.ceil(count / cols);
        totalHeight = rows * cell + (rows - 1) * GAP;
        maxHeight = cell;
    }

    for (let i = 0; i < count; i++) {
        const band = Math.floor(ys[i] / BAND);
        const list = bands.get(band);
        if (list) list.push(i);
        else bands.set(band, [i]);
    }

    return {xs, ys, ws, hs, totalHeight, maxHeight, bands};
}

export function visibleIndices(layout: GridLayout, top: number, bottom: number): number[] {
    const out: number[] = [];
    const first = Math.floor(Math.max(0, top - layout.maxHeight) / BAND);
    const last = Math.floor(Math.max(0, bottom) / BAND);

    for (let band = first; band <= last; band++) {
        const list = layout.bands.get(band);
        if (!list) continue;
        for (const i of list) {
            if (layout.ys[i] < bottom && layout.ys[i] + layout.hs[i] > top) out.push(i);
        }
    }
    return out;
}