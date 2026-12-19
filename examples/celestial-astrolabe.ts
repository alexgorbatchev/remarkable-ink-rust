// Generates a Renaissance-style Celestial Astrolabe & Mariner's Compass Rose
// as a pure declarative InkScene JSON file for remarkable-ink / remarkable-cli.

import { writeFileSync } from "node:fs";

const outPath = process.argv[2];
if (!outPath) {
  console.error("Usage: bun examples/celestial-astrolabe.ts <out.json>");
  process.exit(1);
}

const CX = 0;
const CY = 1010;

const rgba = (r: number, g: number, b: number, a = 254) => ({
  rgba: { r, g, b, a },
});

const rad = (deg: number) => (deg * Math.PI) / 180;
const pt = (x: number, y: number): [number, number] => [
  Math.round(x * 100) / 100,
  Math.round(y * 100) / 100,
];

// Build an ornate pointed compass facet (left shaded half + right light half)
// oriented along angle `angleDeg` (0 = North / up).
function compassNeedleHalves(
  cx: number,
  cy: number,
  angleDeg: number,
  length: number,
  halfWidth: number,
  innerRadius: number,
): { left: [number, number][]; right: [number, number][] } {
  const a = rad(angleDeg - 90);
  const perp = a + Math.PI / 2;
  const tip = pt(cx + Math.cos(a) * length, cy + Math.sin(a) * length);
  const base = pt(cx + Math.cos(a) * innerRadius, cy + Math.sin(a) * innerRadius);
  const waistDist = innerRadius + (length - innerRadius) * 0.24;
  const wx = cx + Math.cos(a) * waistDist;
  const wy = cy + Math.sin(a) * waistDist;
  const leftCorner = pt(wx - Math.cos(perp) * halfWidth, wy - Math.sin(perp) * halfWidth);
  const rightCorner = pt(wx + Math.cos(perp) * halfWidth, wy + Math.sin(perp) * halfWidth);
  return {
    left: [base, leftCorner, tip],
    right: [base, tip, rightCorner],
  };
}

// Deterministic PRNG for starfield placement
let seed = 0x51a7_c0de;
function rand(): number {
  seed = (Math.imul(seed, 1664525) + 1013904223) >>> 0;
  return seed / 4294967296;
}

const washes: unknown[] = [];
const frame: unknown[] = [];
const rings: unknown[] = [];
const compass: unknown[] = [];
const stars: unknown[] = [];

// ---------------------------------------------------------------------------
// Layer 1: Subtle vellum & celestial washes
// ---------------------------------------------------------------------------
// Warm ivory parchment ground tint (flat opaque Paintbrush — zero Multiply overlap bands)
washes.push({
  type: "rect",
  x: -726,
  y: 84,
  width: 1452,
  height: 1992,
  fill: {
    pattern: { kind: "parallel-hatch", angle_deg: 0, spacing: 26 },
    brush: "wash-parchment",
  },
});

// Outer zodiac ring subtle burnished gold wash (approximated by concentric annulus arcs)
for (let i = 0; i < 36; i++) {
  const a0 = i * 10;
  const a1 = a0 + 10;
  const rIn = 556;
  const rOut = 626;
  const poly = [
    pt(CX + Math.cos(rad(a0)) * rIn, CY + Math.sin(rad(a0)) * rIn),
    pt(CX + Math.cos(rad(a0)) * rOut, CY + Math.sin(rad(a0)) * rOut),
    pt(CX + Math.cos(rad(a1)) * rOut, CY + Math.sin(rad(a1)) * rOut),
    pt(CX + Math.cos(rad(a1)) * rIn, CY + Math.sin(rad(a1)) * rIn),
  ];
  washes.push({
    type: "polygon",
    points: poly,
    fill: {
      pattern: { kind: "parallel-hatch", angle_deg: a0 + 95, spacing: 11 },
      brush: i % 2 === 0 ? "wash-gold-light" : "wash-teal-light",
    },
  });
}

// Deep celestial slate-indigo tympan disc (flat opaque Paintbrush)
washes.push({
  type: "circle",
  center: [CX, CY],
  radius: 538,
  segments: 96,
  fill: {
    pattern: { kind: "parallel-hatch", angle_deg: 0, spacing: 20 },
    brush: "wash-indigo",
  },
});

// Warm golden glow inside inner compass medallion (flat opaque Paintbrush)
washes.push({
  type: "circle",
  center: [CX, CY],
  radius: 264,
  segments: 72,
  fill: {
    pattern: { kind: "parallel-hatch", angle_deg: 0, spacing: 18 },
    brush: "wash-gold",
  },
});

// Corner celestial quadrants with stippled star dust
for (const [sx, sy] of [
  [-1, -1],
  [1, -1],
  [-1, 1],
  [1, 1],
]) {
  const x0 = sx < 0 ? -705 : 430;
  const x1 = sx < 0 ? -430 : 705;
  const y0 = sy < 0 ? 110 : 1650;
  const y1 = sy < 0 ? 410 : 1960;
  washes.push({
    type: "polygon",
    points: [pt(x0, y0), pt(x1, y0), pt(x1, y1), pt(x0, y1)],
    fill: {
      pattern: {
        kind: "stipple",
        spacing: 24,
        min_distance: 14,
        seed: ((sx + 2) * 31 + (sy + 2) * 97) >>> 0,
      },
      brush: "stipple-indigo",
    },
  });
}

// ---------------------------------------------------------------------------
// Layer 2: Engraved Renaissance Chart Frame & Corner Rosettes
// ---------------------------------------------------------------------------
frame.push(
  { type: "rect", x: -735, y: 75, width: 1470, height: 2010, brush: "ink-bold" },
  { type: "rect", x: -720, y: 90, width: 1440, height: 1980, brush: "gold-med" },
  { type: "rect", x: -708, y: 102, width: 1416, height: 1956, brush: "ink-fine" },
);

// Precision graduated border ticks (top/bottom & left/right chart scales)
for (let x = -660; x <= 660; x += 30) {
  const major = x % 120 === 0;
  const len = major ? 15 : 8;
  frame.push(
    { type: "polyline", points: [pt(x, 75), pt(x, 75 + len)], brush: "ink-hair" },
    { type: "polyline", points: [pt(x, 2085 - len), pt(x, 2085)], brush: "ink-hair" },
  );
}
for (let y = 150; y <= 2010; y += 30) {
  const major = (y - 150) % 120 === 0;
  const len = major ? 15 : 8;
  frame.push(
    { type: "polyline", points: [pt(-735, y), pt(-735 + len, y)], brush: "ink-hair" },
    { type: "polyline", points: [pt(735 - len, y), pt(735, y)], brush: "ink-hair" },
  );
}

// Ornate 4-way mirrored corner brackets & rosettes
frame.push({
  type: "group",
  repeat: { kind: "mirror-xy", origin: [0, 1080], include_original: true },
  elements: [
    // Corner quarter-circle medallion
    {
      type: "arc",
      center: [-708, 102],
      radius: 112,
      start_angle_deg: 0,
      end_angle_deg: 90,
      segments: 36,
      brush: "ink-med",
    },
    {
      type: "arc",
      center: [-708, 102],
      radius: 96,
      start_angle_deg: 0,
      end_angle_deg: 90,
      segments: 32,
      brush: "gold-med",
    },
    {
      type: "arc",
      center: [-708, 102],
      radius: 56,
      start_angle_deg: 0,
      end_angle_deg: 90,
      segments: 24,
      brush: "vermilion-fine",
    },
    // Corner filigree curves
    {
      type: "cubic-bezier",
      p0: [-596, 102],
      p1: [-540, 102],
      p2: [-520, 140],
      p3: [-556, 170],
      brush: "gold-fine",
    },
    {
      type: "cubic-bezier",
      p0: [-708, 214],
      p1: [-708, 270],
      p2: [-670, 290],
      p3: [-640, 254],
      brush: "gold-fine",
    },
    // Radial fan rays inside corner medallion
    {
      type: "polyline",
      points: [pt(-708, 102), pt(-612, 142)],
      brush: "ink-hair",
    },
    {
      type: "polyline",
      points: [pt(-708, 102), pt(-634, 176)],
      brush: "ink-hair",
    },
    {
      type: "polyline",
      points: [pt(-708, 102), pt(-668, 198)],
      brush: "ink-hair",
    },
  ],
});

// Top Astrolabe Throne & Suspension Ring (mirrored left-right)
frame.push(
  { type: "circle", center: [0, 206], radius: 56, segments: 64, brush: "gold-bold" },
  { type: "circle", center: [0, 206], radius: 42, segments: 56, brush: "ink-med" },
  { type: "circle", center: [0, 206], radius: 14, segments: 32, brush: "vermilion-med" },
  {
    type: "group",
    repeat: { kind: "mirror-x", axis_x: 0, include_original: true },
    elements: [
      {
        type: "cubic-bezier",
        p0: [0, 262],
        p1: [42, 264],
        p2: [80, 326],
        p3: [182, 368],
        brush: "ink-bold",
      },
      {
        type: "cubic-bezier",
        p0: [0, 278],
        p1: [34, 282],
        p2: [70, 336],
        p3: [154, 372],
        brush: "gold-med",
      },
      {
        type: "cubic-bezier",
        p0: [38, 304],
        p1: [76, 286],
        p2: [112, 314],
        p3: [88, 344],
        brush: "ink-fine",
      },
      {
        type: "circle",
        center: [66, 318],
        radius: 10,
        segments: 24,
        brush: "vermilion-fine",
      },
    ],
  },
);

// ---------------------------------------------------------------------------
// Layer 3: Astrolabe Mater Rings, Stereographic Almucantars & Ecliptic Rete
// ---------------------------------------------------------------------------
const mainRings: [number, string][] = [
  [650, "ink-bold"],
  [638, "gold-med"],
  [626, "ink-fine"],
  [556, "ink-bold"],
  [544, "gold-fine"],
  [538, "ink-fine"],
  [446, "teal-fine"],
  [350, "ink-hair"],
  [268, "gold-med"],
  [254, "ink-fine"],
];
for (const [r, brush] of mainRings) {
  rings.push({
    type: "circle",
    center: [CX, CY],
    radius: r,
    segments: 120,
    brush,
  });
}

// 72-fold degree graduations (5 deg), 24-fold hour ticks (15 deg), 12-fold zodiac dividers (30 deg)
rings.push(
  {
    type: "group",
    repeat: { kind: "radial", center: [CX, CY], count: 72 },
    elements: [
      {
        type: "polyline",
        points: [pt(CX, CY - 626), pt(CX, CY - 610)],
        brush: "ink-hair",
      },
    ],
  },
  {
    type: "group",
    repeat: { kind: "radial", center: [CX, CY], count: 24 },
    elements: [
      {
        type: "polyline",
        points: [pt(CX, CY - 626), pt(CX, CY - 594)],
        brush: "ink-fine",
      },
    ],
  },
  {
    type: "group",
    repeat: { kind: "radial", center: [CX, CY], count: 12 },
    elements: [
      {
        type: "polyline",
        points: [pt(CX, CY - 626), pt(CX, CY - 556)],
        brush: "ink-bold",
      },
      // Delicate diamond emblem centered in each 30-degree zodiac cell (at +15 deg)
      {
        type: "polygon",
        points: [
          pt(CX + Math.sin(rad(15)) * 576, CY - Math.cos(rad(15)) * 576),
          pt(CX + Math.sin(rad(13.2)) * 591, CY - Math.cos(rad(13.2)) * 591),
          pt(CX + Math.sin(rad(15)) * 606, CY - Math.cos(rad(15)) * 606),
          pt(CX + Math.sin(rad(16.8)) * 591, CY - Math.cos(rad(16.8)) * 591),
        ],
        brush: "vermilion-fine",
      },
    ],
  },
);

// Equatorial crosshairs (meridian + east-west horizon line)
rings.push(
  { type: "polyline", points: [pt(CX - 538, CY), pt(CX + 538, CY)], brush: "ink-hair" },
  { type: "polyline", points: [pt(CX, CY - 538), pt(CX, CY + 538)], brush: "ink-hair" },
  // 16 subtle rhumb lines radiating outward from the inner ring
  {
    type: "group",
    repeat: { kind: "radial", center: [CX, CY], count: 16 },
    elements: [
      {
        type: "polyline",
        points: [pt(CX, CY - 268), pt(CX, CY - 538)],
        brush: "teal-hair",
      },
    ],
  },
);

// Stereographic altitude arcs (Almucantars) — family of nested circles shifted toward zenith,
// clipped cleanly inside the R = 538 tympan plate!
function clippedCircleArc(
  cx: number,
  cy: number,
  r: number,
  clipCx: number,
  clipCy: number,
  clipR: number,
  brush: string,
  steps = 160,
): void {
  let run: [number, number][] = [];
  for (let i = 0; i <= steps; i++) {
    const a = (i / steps) * Math.PI * 2;
    const x = cx + Math.cos(a) * r;
    const y = cy + Math.sin(a) * r;
    const inside = Math.hypot(x - clipCx, y - clipCy) <= clipR - 2;
    if (inside) {
      run.push(pt(x, y));
    } else if (run.length >= 2) {
      rings.push({ type: "polyline", points: run, brush });
      run = [];
    } else {
      run = [];
    }
  }
  if (run.length >= 2) {
    rings.push({ type: "polyline", points: run, brush });
  }
}

for (const [dy, r] of [
  [-240, 120],
  [-210, 185],
  [-175, 255],
  [-135, 330],
  [-90, 410],
  [-35, 495],
  [35, 585],
]) {
  clippedCircleArc(CX, CY + dy, r, CX, CY, 538, "teal-hair", 180);
}

// Off-center Ecliptic Rete Circle (classic astrolabe signature!)
const ECX = CX;
const ECY = CY - 108;
const ER_OUT = 382;
const ER_IN = 342;
rings.push(
  { type: "circle", center: [ECX, ECY], radius: ER_OUT, segments: 112, brush: "gold-bold" },
  { type: "circle", center: [ECX, ECY], radius: ER_IN, segments: 108, brush: "ink-med" },
  {
    type: "group",
    repeat: { kind: "radial", center: [ECX, ECY], count: 36 },
    elements: [
      {
        type: "polyline",
        points: [pt(ECX, ECY - ER_OUT), pt(ECX, ECY - ER_IN)],
        brush: "gold-fine",
      },
    ],
  },
  {
    type: "group",
    repeat: { kind: "radial", center: [ECX, ECY], count: 12 },
    elements: [
      {
        type: "polyline",
        points: [pt(ECX, ECY - ER_OUT), pt(ECX, ECY - ER_IN)],
        brush: "ink-med",
      },
    ],
  },
);

// Sacred Geometry inscribed 12-pointed star polygon (Dodecagram: 3 rotated squares)
for (const rotDeg of [0, 30, 60]) {
  const sq: [number, number][] = [];
  for (let k = 0; k < 4; k++) {
    const a = rad(rotDeg + k * 90);
    sq.push(pt(CX + Math.cos(a) * 446, CY + Math.sin(a) * 446));
  }
  rings.push({
    type: "polygon",
    points: sq,
    brush: rotDeg === 0 ? "gold-fine" : "teal-hair",
  });
}

// ---------------------------------------------------------------------------
// Layer 4: 16-Point Two-Tone Mariner's Compass Rose & Lunar Phase Frieze
// ---------------------------------------------------------------------------
// Tertiary 8 needles (22.5, 67.5, ...)
for (let i = 0; i < 8; i++) {
  const angle = 22.5 + i * 45;
  const { left, right } = compassNeedleHalves(CX, CY, angle, 245, 22, 34);
  compass.push(
    {
      type: "polygon",
      points: left,
      brush: "teal-fine",
      fill: {
        pattern: { kind: "parallel-hatch", angle_deg: angle + 45, spacing: 6.5 },
        brush: "teal-hair",
      },
    },
    { type: "polygon", points: right, brush: "teal-fine" },
  );
}

// Secondary intercardinal 4 needles (NE, SE, SW, NW)
for (let i = 0; i < 4; i++) {
  const angle = 45 + i * 90;
  const { left, right } = compassNeedleHalves(CX, CY, angle, 336, 36, 34);
  compass.push(
    {
      type: "polygon",
      points: left,
      brush: "gold-bold",
      fill: {
        pattern: { kind: "cross-hatch", primary_angle_deg: angle + 35, secondary_angle_deg: angle - 35, spacing: 7.5 },
        brush: "gold-fine",
      },
    },
    {
      type: "polygon",
      points: right,
      brush: "ink-med",
      fill: {
        pattern: { kind: "parallel-hatch", angle_deg: angle + 90, spacing: 11 },
        brush: "wash-parchment-stroke",
      },
    },
  );
}

// Primary cardinal 4 needles (N, E, S, W) — bold Prussian indigo + crimson North star!
for (let i = 0; i < 4; i++) {
  const angle = i * 90;
  const isNorth = i === 0;
  const { left, right } = compassNeedleHalves(CX, CY, angle, isNorth ? 480 : 420, 52, 34);
  compass.push(
    {
      type: "polygon",
      points: left,
      brush: isNorth ? "vermilion-bold" : "ink-bold",
      fill: {
        pattern: {
          kind: "cross-hatch",
          primary_angle_deg: angle + 30,
          secondary_angle_deg: angle - 30,
          spacing: 6.0,
        },
        brush: isNorth ? "vermilion-med" : "ink-med",
      },
    },
    {
      type: "polygon",
      points: right,
      brush: isNorth ? "vermilion-bold" : "ink-bold",
      fill: {
        pattern: { kind: "contour-hatch", spacing: 9.0, max_rings: 3 },
        brush: "gold-fine",
      },
    },
  );
}

// Central engraved boss & nested solar rosette
compass.push(
  {
    type: "circle",
    center: [CX, CY],
    radius: 54,
    segments: 56,
    brush: "ink-bold",
    fill: { pattern: { kind: "contour-hatch", spacing: 7.0, max_rings: 5 }, brush: "gold-med" },
  },
  { type: "circle", center: [CX, CY], radius: 34, segments: 48, brush: "ink-bold" },
  {
    type: "circle",
    center: [CX, CY],
    radius: 16,
    segments: 32,
    brush: "vermilion-bold",
    fill: { pattern: { kind: "contour-hatch", spacing: 4.5 }, brush: "vermilion-med" },
  },
);

// Diagonal Astrolabe Alidade (sighting rule across the entire instrument at -28 deg)
const alidadeA = rad(-28);
const alidadePerp = alidadeA + Math.PI / 2;
const alLen = 635;
const alW = 14;
const alPoly = [
  pt(CX - Math.cos(alidadeA) * alLen, CY - Math.sin(alidadeA) * alLen),
  pt(
    CX - Math.cos(alidadeA) * (alLen - 48) + Math.cos(alidadePerp) * alW,
    CY - Math.sin(alidadeA) * (alLen - 48) + Math.sin(alidadePerp) * alW,
  ),
  pt(
    CX + Math.cos(alidadeA) * (alLen - 48) + Math.cos(alidadePerp) * alW,
    CY + Math.sin(alidadeA) * (alLen - 48) + Math.sin(alidadePerp) * alW,
  ),
  pt(CX + Math.cos(alidadeA) * alLen, CY + Math.sin(alidadeA) * alLen),
  pt(
    CX + Math.cos(alidadeA) * (alLen - 48) - Math.cos(alidadePerp) * alW,
    CY + Math.sin(alidadeA) * (alLen - 48) - Math.sin(alidadePerp) * alW,
  ),
  pt(
    CX - Math.cos(alidadeA) * (alLen - 48) - Math.cos(alidadePerp) * alW,
    CY - Math.sin(alidadeA) * (alLen - 48) - Math.sin(alidadePerp) * alW,
  ),
];
compass.push({
  type: "polygon",
  points: alPoly,
  brush: "gold-bold",
});

// Bottom Lunar Phase Frieze (7 phases at y = 1855)
const lunarY = 1855;
const lunarR = 44;
compass.push(
  { type: "polyline", points: [pt(-620, lunarY - 82), pt(620, lunarY - 82)], brush: "gold-med" },
  { type: "polyline", points: [pt(-620, lunarY - 74), pt(620, lunarY - 74)], brush: "ink-hair" },
  { type: "polyline", points: [pt(-620, lunarY + 82), pt(620, lunarY + 82)], brush: "gold-med" },
  { type: "polyline", points: [pt(-620, lunarY + 74), pt(620, lunarY + 74)], brush: "ink-hair" },
  { type: "polyline", points: [pt(-560, lunarY), pt(560, lunarY)], brush: "teal-hair" },
);

// Draw 7 lunar phases: [-3..3] -> dark new moon -> crescent -> quarter -> full gold moon -> ...
for (let idx = -3; idx <= 3; idx++) {
  const mx = idx * 172;
  const phase = idx; // -3 new, -2 waxing crescent, -1 first quarter, 0 full, 1 last quarter, 2 waning crescent, 3 new
  // Outer circle
  compass.push({
    type: "circle",
    center: [mx, lunarY],
    radius: lunarR,
    segments: 48,
    brush: phase === 0 ? "gold-bold" : "ink-med",
  });
  if (phase === 0) {
    // Full golden sun/moon medallion with 16 delicate solar rays
    compass.push(
      {
        type: "circle",
        center: [mx, lunarY],
        radius: lunarR - 4,
        segments: 48,
        brush: "gold-fine",
        fill: { pattern: { kind: "contour-hatch", spacing: 6.5 }, brush: "gold-med" },
      },
      {
        type: "group",
        repeat: { kind: "radial", center: [mx, lunarY], count: 16 },
        elements: [
          {
            type: "polyline",
            points: [pt(mx, lunarY - lunarR - 6), pt(mx, lunarY - lunarR - 20)],
            brush: "gold-fine",
          },
        ],
      },
    );
  } else if (Math.abs(phase) === 3) {
    // New moon: dense dark indigo cross-hatching
    compass.push({
      type: "circle",
      center: [mx, lunarY],
      radius: lunarR - 2,
      segments: 40,
      fill: {
        pattern: {
          kind: "cross-hatch",
          primary_angle_deg: 35,
          secondary_angle_deg: -35,
          spacing: 6.5,
        },
        brush: "ink-fine",
      },
    });
  } else {
    // Crescent / quarter shadow polygon bounded by outer arc + inner terminator ellipse
    const darkOnLeft = phase < 0;
    const termScale = Math.abs(phase) === 1 ? 0.02 : 0.52;
    const shadowPts: [number, number][] = [];
    const steps = 28;
    // Outer semicircle on the dark side
    for (let s = 0; s <= steps; s++) {
      const a = -Math.PI / 2 + (s / steps) * Math.PI * (darkOnLeft ? -1 : 1);
      shadowPts.push(pt(mx + Math.cos(a) * (lunarR - 2), lunarY + Math.sin(a) * (lunarR - 2)));
    }
    // Inner terminator curve returning from bottom to top
    for (let s = steps; s >= 0; s--) {
      const a = -Math.PI / 2 + (s / steps) * Math.PI * (darkOnLeft ? -1 : 1);
      const tx = Math.cos(a) * (lunarR - 2) * termScale * (Math.abs(phase) === 2 ? -1 : 1);
      const ty = Math.sin(a) * (lunarR - 2);
      shadowPts.push(pt(mx + tx, lunarY + ty));
    }
    compass.push({
      type: "polygon",
      points: shadowPts,
      brush: "ink-hair",
      fill: {
        pattern: { kind: "parallel-hatch", angle_deg: 42, spacing: 5.5 },
        brush: "ink-fine",
      },
    });
  }
}

// ---------------------------------------------------------------------------
// Layer 5: Engraved 8-Point Stars & Constellations
// ---------------------------------------------------------------------------
function addEngravedStar(sx: number, sy: number, rBig: number, brush: string): void {
  const rSmall = rBig * 0.42;
  stars.push(
    {
      type: "group",
      repeat: { kind: "radial", center: [sx, sy], count: 4 },
      elements: [
        { type: "polyline", points: [pt(sx, sy - rBig), pt(sx, sy + rBig)], brush },
      ],
    },
    {
      type: "group",
      repeat: { kind: "radial", center: [sx, sy], count: 4, start_angle_deg: 45 },
      elements: [
        { type: "polyline", points: [pt(sx, sy - rSmall), pt(sx, sy + rSmall)], brush },
      ],
    },
    { type: "circle", center: [sx, sy], radius: Math.max(3, rBig * 0.18), segments: 12, brush },
  );
}

// Prominent corner & orbital stars with constellation links
const constellations: [number, number][][] = [
  [
    [-610, 320],
    [-510, 260],
    [-420, 315],
    [-330, 240],
    [-250, 290],
  ],
  [
    [255, 275],
    [355, 225],
    [455, 295],
    [545, 250],
    [625, 330],
  ],
  [
    [-625, 1660],
    [-525, 1595],
    [-430, 1675],
    [-560, 1730],
  ],
  [
    [445, 1665],
    [540, 1590],
    [630, 1655],
    [575, 1735],
  ],
];

for (const chain of constellations) {
  stars.push({
    type: "polyline",
    points: chain,
    brush: "gold-hair",
  });
  for (const [sx, sy] of chain) {
    addEngravedStar(sx, sy, 14 + rand() * 8, "gold-med");
  }
}

// Rete star pointers (classic curved astrolabe pointers inside the sky disc)
const reteStars: [number, number, number][] = [
  [-220, 740, 14],
  [245, 765, 15],
  [-325, 1185, 13],
  [305, 1215, 14],
  [95, 645, 12],
  [-135, 1365, 12],
];
for (const [sx, sy, sr] of reteStars) {
  addEngravedStar(sx, sy, sr, "vermilion-fine");
}

const scene = {
  profile: "paper-pro",
  orientation: "portrait",
  coordinate_space: "native",
  seed: 20261218,
  brushes: {
    "ink-bold": {
      tool: "calligraphy",
      color: rgba(23, 34, 59),
      base_width: 6.2,
      spacing: 4.5,
      taper: { start_fraction: 0.08, end_fraction: 0.08, min_scale: 0.7, power: 1.2 },
    },
    "ink-med": {
      tool: "fineliner",
      color: rgba(23, 34, 59),
      base_width: 3.6,
      spacing: 4.5,
    },
    "ink-fine": {
      tool: "fineliner",
      color: rgba(30, 44, 74),
      base_width: 2.3,
      spacing: 4.5,
    },
    "ink-hair": {
      tool: "fineliner",
      color: rgba(45, 60, 92),
      base_width: 1.5,
      spacing: 5.0,
    },
    "gold-bold": {
      tool: "calligraphy",
      color: rgba(178, 130, 42),
      base_width: 5.8,
      spacing: 4.5,
      taper: { start_fraction: 0.08, end_fraction: 0.08, min_scale: 0.72, power: 1.2 },
    },
    "gold-med": {
      tool: "fineliner",
      color: rgba(182, 134, 44),
      base_width: 3.4,
      spacing: 4.5,
    },
    "gold-fine": {
      tool: "fineliner",
      color: rgba(186, 140, 50),
      base_width: 2.2,
      spacing: 5.0,
    },
    "gold-hair": {
      tool: "fineliner",
      color: rgba(172, 132, 58),
      base_width: 1.5,
      spacing: 5.5,
    },
    "vermilion-bold": {
      tool: "calligraphy",
      color: rgba(164, 46, 38),
      base_width: 5.6,
      spacing: 4.5,
      taper: { start_fraction: 0.08, end_fraction: 0.08, min_scale: 0.72, power: 1.2 },
    },
    "vermilion-med": {
      tool: "fineliner",
      color: rgba(168, 52, 42),
      base_width: 3.2,
      spacing: 4.5,
    },
    "vermilion-fine": {
      tool: "fineliner",
      color: rgba(168, 52, 42),
      base_width: 2.2,
      spacing: 4.5,
    },
    "teal-fine": {
      tool: "fineliner",
      color: rgba(38, 102, 108),
      base_width: 2.4,
      spacing: 4.5,
    },
    "teal-hair": {
      tool: "fineliner",
      color: rgba(48, 114, 118),
      base_width: 1.5,
      spacing: 5.5,
    },
    "stipple-indigo": {
      tool: "fineliner",
      color: rgba(42, 58, 92),
      base_width: 2.4,
      spacing: 3.0,
    },
    "wash-parchment": {
      tool: "paintbrush",
      color: rgba(242, 236, 222, 254),
      base_width: 44.0,
      spacing: 14.0,
    },
    "wash-parchment-stroke": {
      tool: "fineliner",
      color: rgba(232, 220, 192),
      base_width: 3.0,
      spacing: 5.0,
    },
    "wash-indigo": {
      tool: "paintbrush",
      color: rgba(206, 214, 224, 254),
      base_width: 36.0,
      spacing: 12.0,
    },
    "wash-gold": {
      tool: "paintbrush",
      color: rgba(236, 224, 194, 254),
      base_width: 32.0,
      spacing: 12.0,
    },
    "wash-gold-light": {
      tool: "paintbrush",
      color: rgba(226, 206, 162, 254),
      base_width: 12.0,
      spacing: 8.0,
    },
    "wash-teal-light": {
      tool: "paintbrush",
      color: rgba(202, 218, 216, 254),
      base_width: 12.0,
      spacing: 8.0,
    },
  },
  layers: [
    { name: "parchment-washes", visible: true, elements: washes },
    { name: "astrolabe-frame", visible: true, elements: frame },
    { name: "celestial-rings", visible: true, elements: rings },
    { name: "compass-rose", visible: true, elements: compass },
    { name: "starfield", visible: true, elements: stars },
  ],
};

writeFileSync(outPath, JSON.stringify(scene, null, 2));
console.log(`Wrote ${outPath}`);
