export const PALETTE = [
  "#7762d7",
  "#168b8c",
  "#cf754c",
  "#487bc1",
  "#ad5b99",
  "#8b9354",
];
export const COLLECTIONS = {
  "Countries & capitals": [
    "France",
    "Paris",
    "Germany",
    "Berlin",
    "Italy",
    "Rome",
    "Japan",
    "Tokyo",
    "China",
    "Beijing",
    "Spain",
    "Madrid",
    "England",
    "London",
    "Canada",
    "Ottawa",
    "India",
    "Delhi",
  ],
  Animals: [
    "cat",
    "dog",
    "horse",
    "lion",
    "tiger",
    "elephant",
    "mouse",
    "rabbit",
    "wolf",
    "bear",
    "bird",
    "fish",
    "dolphin",
    "whale",
    "monkey",
  ],
  Food: [
    "apple",
    "orange",
    "banana",
    "pear",
    "peach",
    "grape",
    "potato",
    "tomato",
    "carrot",
    "bread",
    "rice",
    "cheese",
    "milk",
    "coffee",
    "tea",
  ],
  Professions: [
    "doctor",
    "nurse",
    "teacher",
    "engineer",
    "scientist",
    "lawyer",
    "professor",
    "artist",
    "writer",
    "chef",
    "farmer",
  ],
  "Science & mathematics": [
    "science",
    "mathematics",
    "physics",
    "chemistry",
    "biology",
    "algebra",
    "geometry",
    "calculus",
    "theorem",
    "equation",
    "atom",
    "molecule",
  ],
  Technology: [
    "computer",
    "software",
    "hardware",
    "programming",
    "internet",
    "algorithm",
    "database",
    "network",
    "processor",
    "robot",
    "technology",
  ],
  Sports: [
    "football",
    "soccer",
    "basketball",
    "baseball",
    "tennis",
    "cricket",
    "golf",
    "hockey",
    "swimming",
    "running",
  ],
  Emotions: [
    "happy",
    "sad",
    "angry",
    "joy",
    "fear",
    "love",
    "hate",
    "calm",
    "excited",
    "anxious",
    "confident",
  ],
  Family: [
    "man",
    "woman",
    "king",
    "queen",
    "father",
    "mother",
    "son",
    "daughter",
    "brother",
    "sister",
    "uncle",
    "aunt",
    "husband",
    "wife",
  ],
  Grammar: [
    "walk",
    "walking",
    "walked",
    "run",
    "running",
    "swim",
    "swimming",
    "good",
    "better",
    "best",
    "big",
    "bigger",
    "biggest",
    "small",
    "smaller",
    "smallest",
  ],
};
export function wordCategory(word) {
  return (
    Object.entries(COLLECTIONS).find(([, words]) =>
      words.includes(word),
    )?.[0] || "Uncategorized"
  );
}

/** Orthographic view of the same global PCA basis. A single scale is used on
 * both axes. Rotation changes only the camera, never embedding coordinates. */
export class ScatterPlot {
  constructor(
    host,
    {
      onSelect = () => {},
      label = "Word embeddings in principal-component coordinates",
    } = {},
  ) {
    this.host = host;
    host.classList.add("embedding-plot");
    this.canvas = document.createElement("canvas");
    this.canvas.tabIndex = 0;
    this.canvas.setAttribute("role", "img");
    this.canvas.setAttribute(
      "aria-label",
      label +
        ". Drag to pan in 2D or rotate in 3D; scroll to zoom. Use adjacent search for keyboard selection.",
    );
    this.tooltip = document.createElement("div");
    this.tooltip.className = "plot-tooltip";
    this.tooltip.hidden = true;
    host.append(this.canvas, this.tooltip);
    this.ctx = this.canvas.getContext("2d");
    this.onSelect = onSelect;
    this.points = [];
    this.arrows = [];
    this.selected = new Set();
    this.dimension = 2;
    this.zoom = 1;
    this.pan = [0, 0];
    this.rotation = [0.35, -0.3];
    this.screens = [];
    this.observer = new ResizeObserver(() => this.draw());
    this.observer.observe(host);
    this.canvas.addEventListener(
      "wheel",
      (e) => {
        e.preventDefault();
        this.zoom = Math.max(
          0.2,
          Math.min(20, this.zoom * Math.exp(-e.deltaY * 0.0015)),
        );
        this.draw();
      },
      { passive: false },
    );
    this.canvas.addEventListener("pointerdown", (e) => {
      this.drag = [e.clientX, e.clientY];
      this.moved = false;
      this.canvas.setPointerCapture(e.pointerId);
    });
    this.canvas.addEventListener("pointermove", (e) => {
      const r = this.canvas.getBoundingClientRect(),
        x = e.clientX - r.left,
        y = e.clientY - r.top;
      if (this.drag) {
        const dx = e.clientX - this.drag[0],
          dy = e.clientY - this.drag[1];
        if (Math.abs(dx) + Math.abs(dy) > 1) this.moved = true;
        if (this.dimension === 3) {
          this.rotation[0] += dx * 0.008;
          this.rotation[1] += dy * 0.008;
        } else {
          this.pan[0] += dx;
          this.pan[1] += dy;
        }
        this.drag = [e.clientX, e.clientY];
        this.draw();
        return;
      }
      let near = null,
        best = 81;
      for (const p of this.screens) {
        const d = (x - p.x) ** 2 + (y - p.y) ** 2;
        if (d < best) {
          best = d;
          near = p;
        }
      }
      this.hover = near;
      this.tooltip.hidden = !near;
      if (near) {
        this.tooltip.textContent = near.word;
        this.tooltip.style.left = Math.min(x + 12, r.width - 150) + "px";
        this.tooltip.style.top = Math.max(6, y - 30) + "px";
      }
    });
    this.canvas.addEventListener("pointerup", (e) => {
      const moved = this.moved;
      this.drag = null;
      if (!moved) {
        const r = this.canvas.getBoundingClientRect();
        let p = null,
          best = 196;
        for (const s of this.screens) {
          const d =
            (s.x - e.clientX + r.left) ** 2 + (s.y - e.clientY + r.top) ** 2;
          if (d < best) {
            best = d;
            p = s;
          }
        }
        if (p) this.onSelect(p.word);
      }
    });
    this.canvas.addEventListener("pointerleave", () => {
      this.tooltip.hidden = true;
    });
    this.canvas.addEventListener("keydown", (e) => {
      if (e.key === "+" || e.key === "=")
        this.zoom = Math.min(20, this.zoom * 1.2);
      else if (e.key === "-") this.zoom = Math.max(0.2, this.zoom / 1.2);
      else if (e.key === "Home") this.reset();
      else if (e.key === "ArrowLeft") this.pan[0] -= 20;
      else if (e.key === "ArrowRight") this.pan[0] += 20;
      else if (e.key === "ArrowUp") this.pan[1] -= 20;
      else if (e.key === "ArrowDown") this.pan[1] += 20;
      else return;
      e.preventDefault();
      this.draw();
    });
    this.themeObserver = new MutationObserver(() => this.draw());
    this.themeObserver.observe(document.documentElement, {
      attributes: true,
      attributeFilter: ["data-theme", "class"],
    });
  }
  setData(
    points,
    { selected = [], arrows = [], origin = null, fit = true } = {},
  ) {
    this.points = points;
    this.selected = new Set(selected);
    this.arrows = arrows;
    this.origin = origin;
    if (fit) {
      this.zoom = 1;
      this.pan = [0, 0];
      let min = [Infinity, Infinity, Infinity],
        max = [-Infinity, -Infinity, -Infinity];
      for (const p of [
        ...points,
        ...arrows.flatMap((a) => [{ point: a.from }, { point: a.to }]),
      ])
        for (let j = 0; j < 3; j++) {
          const v = p.point[j] || 0;
          min[j] = Math.min(min[j], v);
          max[j] = Math.max(max[j], v);
        }
      this.center = min.map((v, i) =>
        Number.isFinite(v) ? (v + max[i]) / 2 : 0,
      );
      this.extent2 =
        Math.max(...min.slice(0, 2).map((v, i) => max[i] - v), 0.1) * 1.3;
      this.extent3 = Math.max(...min.map((v, i) => max[i] - v), 0.1) * 1.3;
    }
    this.draw();
  }
  setDimension(d) {
    this.dimension = Number(d);
    this.draw();
  }
  reset() {
    this.zoom = 1;
    this.pan = [0, 0];
    this.rotation = [0.35, -0.3];
    this.draw();
  }
  screen(point) {
    let [x, y, z = 0] = point.map((v, i) => v - (this.center?.[i] || 0));
    if (this.dimension === 3) {
      const [a, b] = this.rotation;
      const nx = x * Math.cos(a) + z * Math.sin(a),
        nz = -x * Math.sin(a) + z * Math.cos(a);
      x = nx;
      y = y * Math.cos(b) - nz * Math.sin(b);
    }
    const scale =
      (Math.min(this.width - 90, this.height - 70) /
        ((this.dimension === 3 ? this.extent3 : this.extent2) || 1)) *
      this.zoom;
    return {
      x: this.width / 2 + x * scale + this.pan[0],
      y: this.height / 2 - y * scale + this.pan[1],
    };
  }
  draw() {
    const r = this.host.getBoundingClientRect();
    if (r.width < 2) return;
    this.width = r.width;
    this.height = r.height || 400;
    const dpr = window.devicePixelRatio || 1;
    this.canvas.width = Math.round(this.width * dpr);
    this.canvas.height = Math.round(this.height * dpr);
    this.canvas.style.width = this.width + "px";
    this.canvas.style.height = this.height + "px";
    const c = this.ctx;
    c.setTransform(dpr, 0, 0, dpr, 0, 0);
    const style = getComputedStyle(this.host);
    const bg =
      style.getPropertyValue("--plot-bg").trim() ||
      style.getPropertyValue("--surface").trim() ||
      "#fbfbfe";
    const ink = style.getPropertyValue("--text").trim() || "#28334d";
    const muted = style.getPropertyValue("--muted").trim() || "#6e778c";
    c.fillStyle = bg;
    c.fillRect(0, 0, this.width, this.height);
    c.strokeStyle = style.getPropertyValue("--border").trim() || "#e5e8f0";
    c.lineWidth = 0.6;
    for (let x = 35; x < this.width; x += 45) {
      c.beginPath();
      c.moveTo(x, 15);
      c.lineTo(x, this.height - 30);
      c.stroke();
    }
    for (let y = 20; y < this.height - 25; y += 45) {
      c.beginPath();
      c.moveTo(25, y);
      c.lineTo(this.width - 20, y);
      c.stroke();
    }
    c.fillStyle = muted;
    c.font = "11px system-ui";
    c.textAlign = "right";
    c.fillText(
      this.dimension === 3 ? "PC1 · PC2 · PC3 / orthographic view" : "PC1",
      this.width - 15,
      this.height - 12,
    );
    c.textAlign = "left";
    c.fillText("PC2", 14, 18);
    this.screens = [];
    const labels = [];
    for (const p of this.points) {
      const s = this.screen(p.point);
      if (s.x < 0 || s.x > this.width || s.y < 0 || s.y > this.height) continue;
      this.screens.push({ ...s, word: p.word });
      const selected = this.selected.has(p.word);
      c.fillStyle = p.color || PALETTE[p.group || 0];
      c.globalAlpha = selected ? 1 : this.points.length > 500 ? 0.23 : 0.75;
      if (selected || this.points.length < 150) {
        c.beginPath();
        c.arc(s.x, s.y, selected ? 4.8 : 3, 0, 2 * Math.PI);
        c.fill();
      } else c.fillRect(s.x - 1, s.y - 1, 2, 2);
      if (selected || p.label || this.points.length <= 35)
        labels.push({ ...s, word: p.word, selected, color: c.fillStyle });
    }
    c.globalAlpha = 1;
    for (const a of this.arrows) {
      const f = this.screen(a.from),
        t = this.screen(a.to);
      const angle = Math.atan2(t.y - f.y, t.x - f.x);
      c.strokeStyle = a.color || PALETTE[1];
      c.lineWidth = 2.2;
      c.setLineDash(a.dashed ? [5, 5] : []);
      c.beginPath();
      c.moveTo(f.x, f.y);
      c.lineTo(t.x, t.y);
      c.stroke();
      c.setLineDash([]);
      c.fillStyle = c.strokeStyle;
      c.beginPath();
      c.moveTo(t.x, t.y);
      c.lineTo(
        t.x - 9 * Math.cos(angle - 0.4),
        t.y - 9 * Math.sin(angle - 0.4),
      );
      c.lineTo(
        t.x - 9 * Math.cos(angle + 0.4),
        t.y - 9 * Math.sin(angle + 0.4),
      );
      c.fill();
      if (a.label)
        labels.push({
          x: (f.x + t.x) / 2,
          y: (f.y + t.y) / 2,
          word: a.label,
          color: c.strokeStyle,
          selected: false,
          arrowLabel: true,
        });
    }
    // Place text without moving the underlying projected point. Priority words
    // get a wider search radius and a leader line when the label is displaced.
    const used = [];
    labels.sort(
      (a, b) =>
        Number(b.selected) - Number(a.selected) ||
        Number(a.arrowLabel) - Number(b.arrowLabel),
    );
    const overlaps = (a, b) =>
      Math.max(0, Math.min(a.x + a.w, b.x + b.w) - Math.max(a.x, b.x)) *
      Math.max(0, Math.min(a.y + a.h, b.y + b.h) - Math.max(a.y, b.y));
    for (const p of labels.slice(0, 70)) {
      c.font = (p.selected ? "600 " : "") + "12px system-ui";
      const tw = c.measureText(p.word).width,
        w = tw + 8,
        h = 19;
      const offsets = [
        [9, -22],
        [9, 5],
        [-w - 9, -22],
        [-w - 9, 5],
        [9, -42],
        [-w - 9, -42],
        [15, 27],
        [-w - 15, 27],
        [24, -62],
        [-w - 24, -62],
        [30, 49],
        [-w - 30, 49],
        [50, -10],
        [-w - 50, -10],
        [70, -80],
        [-w - 70, -80],
        [80, 70],
        [-w - 80, 70],
      ];
      let best = null;
      for (const [dx, dy] of offsets) {
        const rect = {
          x: Math.max(6, Math.min(this.width - w - 6, p.x + dx)),
          y: Math.max(24, Math.min(this.height - h - 30, p.y + dy)),
          w,
          h,
        };
        const collision = used.reduce(
          (sum, other) => sum + overlaps(rect, other),
          0,
        );
        const distance = Math.hypot(rect.x + w / 2 - p.x, rect.y + h / 2 - p.y);
        const cost = collision * 1000 + distance;
        if (!best || cost < best.cost)
          best = { ...rect, cost, collision, distance };
        if (!collision && distance < 30) break;
      }
      if (!best || (!p.selected && best.collision > 0)) continue;
      used.push(best);
      const tx = Math.max(best.x, Math.min(best.x + w, p.x)),
        ty = Math.max(best.y, Math.min(best.y + h, p.y));
      if (Math.hypot(tx - p.x, ty - p.y) > 16) {
        c.strokeStyle = p.color;
        c.globalAlpha = 0.5;
        c.lineWidth = 0.7;
        c.beginPath();
        c.moveTo(p.x, p.y);
        c.lineTo(tx, ty);
        c.stroke();
        c.globalAlpha = 1;
      }
      c.fillStyle = bg;
      c.globalAlpha = 0.94;
      c.fillRect(best.x, best.y, w, h);
      c.globalAlpha = 1;
      c.fillStyle = p.selected ? ink : muted;
      c.textAlign = "left";
      c.fillText(p.word, best.x + 4, best.y + 13);
    }
    if (!this.points.length) {
      c.fillStyle = muted;
      c.font = "14px system-ui";
      c.textAlign = "center";
      c.fillText(
        "Load the original vectors to reveal their geometry",
        this.width / 2,
        this.height / 2,
      );
    }
  }
  export(name = "word2vec-projection.png") {
    const a = document.createElement("a");
    a.download = name;
    a.href = this.canvas.toDataURL("image/png");
    a.click();
  }
  destroy() {
    this.observer.disconnect();
    this.themeObserver.disconnect();
  }
}

export function drawCoordinates(canvas, series) {
  const r = canvas.getBoundingClientRect(),
    w = Math.max(300, r.width),
    h = 210,
    dpr = window.devicePixelRatio || 1;
  canvas.width = w * dpr;
  canvas.height = h * dpr;
  const c = canvas.getContext("2d");
  c.scale(dpr, dpr);
  const max = Math.max(0.001, ...series.flatMap((s) => s.values.map(Math.abs)));
  c.clearRect(0, 0, w, h);
  c.strokeStyle = "#8791a580";
  c.beginPath();
  c.moveTo(35, h / 2);
  c.lineTo(w - 10, h / 2);
  c.stroke();
  const step = (w - 45) / 300;
  series.forEach((s, k) => {
    c.fillStyle = PALETTE[k];
    c.globalAlpha = 0.75;
    for (let i = 0; i < 300; i++) {
      const v = (s.values[i] / max) * (h / 2 - 25);
      c.fillRect(
        35 + i * step + (k * step) / series.length,
        h / 2 - v,
        Math.max(0.5, step / series.length),
        v,
      );
    }
  });
  c.globalAlpha = 1;
  c.fillStyle = "#7b8498";
  c.font = "11px system-ui";
  c.fillText("1", 35, h - 7);
  c.fillText("Coordinate", w / 2 - 25, h - 7);
  c.fillText("300", w - 30, h - 7);
  c.fillText(max.toFixed(2), 0, 24);
  c.fillText((-max).toFixed(2), 0, h - 23);
}

export function mountCosineGeometry(host) {
  host.innerHTML =
    '<canvas class="cosine-geometry" height="230" tabindex="0" role="img" aria-label="Illustrative draggable 2D vectors, with equivalent coordinate controls below"></canvas><div class="controls geometry-controls"><label class="field">u₁ <input type="range" min="-2" max="2" step="0.05" value="1.4" data-geo="0,0"></label><label class="field">u₂ <input type="range" min="-2" max="2" step="0.05" value="0.5" data-geo="0,1"></label><label class="field">v₁ <input type="range" min="-2" max="2" step="0.05" value="0.6" data-geo="1,0"></label><label class="field">v₂ <input type="range" min="-2" max="2" step="0.05" value="1.4" data-geo="1,1"></label></div><p class="geometry-result" aria-live="polite"></p><div class="controls"><button class="button secondary" data-geometry="parallel">Parallel</button><button class="button secondary" data-geometry="orthogonal">Orthogonal</button><button class="button secondary" data-geometry="opposite">Opposite</button><button class="button secondary" data-geometry="magnitude">Different lengths</button></div>';
  const canvas = host.querySelector("canvas"),
    c = canvas.getContext("2d"),
    vectors = [
      [1.4, 0.5],
      [0.6, 1.4],
    ];
  let drag = -1;
  const draw = () => {
    const w = canvas.clientWidth || 400,
      h = 230,
      dpr = window.devicePixelRatio || 1;
    canvas.width = w * dpr;
    canvas.height = h * dpr;
    c.setTransform(dpr, 0, 0, dpr, 0, 0);
    c.clearRect(0, 0, w, h);
    const s = Math.min(w / 5, h / 5),
      cx = w / 2,
      cy = h / 2;
    c.strokeStyle = "#8791a550";
    c.lineWidth = 1;
    c.beginPath();
    c.moveTo(20, cy);
    c.lineTo(w - 20, cy);
    c.moveTo(cx, 10);
    c.lineTo(cx, h - 10);
    c.stroke();
    vectors.forEach(([x, y], i) => {
      const tx = cx + x * s,
        ty = cy - y * s;
      c.strokeStyle = PALETTE[i];
      c.lineWidth = 3;
      c.beginPath();
      c.moveTo(cx, cy);
      c.lineTo(tx, ty);
      c.stroke();
      c.fillStyle = PALETTE[i];
      c.beginPath();
      c.arc(tx, ty, 7, 0, Math.PI * 2);
      c.fill();
      c.font = "600 15px system-ui";
      c.fillText(i ? "v" : "u", tx + 10, ty - 5);
    });
    const [u, v] = vectors,
      nu = Math.hypot(...u),
      nv = Math.hypot(...v),
      cos = nu * nv ? (u[0] * v[0] + u[1] * v[1]) / (nu * nv) : null;
    host.querySelector(".geometry-result").textContent =
      cos === null
        ? "A zero vector has undefined cosine similarity."
        : `cos θ = ${cos.toFixed(4)} · θ = ${((Math.acos(Math.max(-1, Math.min(1, cos))) * 180) / Math.PI).toFixed(1)}° · ‖u‖ = ${nu.toFixed(2)} · ‖v‖ = ${nv.toFixed(2)}`;
  };
  host.querySelectorAll("[data-geo]").forEach((el) =>
    el.addEventListener("input", () => {
      const [i, j] = el.dataset.geo.split(",").map(Number);
      vectors[i][j] = Number(el.value);
      draw();
    }),
  );
  const sync = () => {
    host.querySelectorAll("[data-geo]").forEach((el) => {
      const [i, j] = el.dataset.geo.split(",").map(Number);
      el.value = vectors[i][j];
    });
    draw();
  };
  canvas.addEventListener("pointerdown", (e) => {
    const r = canvas.getBoundingClientRect(),
      s = Math.min(r.width / 5, 230 / 5),
      x = e.clientX - r.left - r.width / 2,
      y = 230 / 2 - e.clientY + r.top;
    drag = vectors
      .map((v) => Math.hypot(x - v[0] * s, y - v[1] * s))
      .reduce((a, d, i, ds) => (d < ds[a] ? i : a), 0);
    canvas.setPointerCapture(e.pointerId);
  });
  canvas.addEventListener("pointermove", (e) => {
    if (drag < 0) return;
    const r = canvas.getBoundingClientRect(),
      s = Math.min(r.width / 5, 230 / 5);
    vectors[drag] = [
      Math.max(-2, Math.min(2, (e.clientX - r.left - r.width / 2) / s)),
      Math.max(-2, Math.min(2, (230 / 2 - e.clientY + r.top) / s)),
    ];
    sync();
  });
  canvas.addEventListener("pointerup", () => (drag = -1));
  host.querySelectorAll("[data-geometry]").forEach((b) =>
    b.addEventListener("click", () => {
      vectors[0] = [1, 0];
      vectors[1] = {
        parallel: [1, 0],
        orthogonal: [0, 1],
        opposite: [-1, 0],
        magnitude: [2, 0],
      }[b.dataset.geometry];
      sync();
    }),
  );
  new ResizeObserver(draw).observe(canvas);
  draw();
}
