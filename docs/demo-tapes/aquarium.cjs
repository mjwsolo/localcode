// npm install --no-save @napi-rs/canvas@0.1.80
// node demo.cjs | ffmpeg -f rawvideo -pix_fmt rgba -s 960x500 -r 25 -i - -filter_complex 'split[a][b];[a]palettegen=stats_mode=diff[p];[b][p]paletteuse=dither=none:diff_mode=rectangle' -loop 0 demo.gif
const { createCanvas } = require("@napi-rs/canvas"),
  { once } = require("events");
const W = 960,
  H = 500,
  c = createCanvas(W, H),
  g = c.getContext("2d");
const ink = "#10141b",
  blue = "#7ea5ff",
  fg = "#eff4ff",
  dim = "#9caabe",
  mint = "#73e9bb";
const clamp = (x) => Math.min(1, Math.max(0, x)),
  ease = (x) => 0.5 - 0.5 * Math.cos(Math.PI * clamp(x)),
  mix = (a, b, t) => a + (b - a) * t;
function box(x, y, w, h, color, r = 0) {
  g.fillStyle = color;
  g.beginPath();
  g.roundRect(x, y, w, h, r);
  g.fill();
}
function label(s, x, y, z = 20, color = fg, bold = false) {
  g.font = (bold ? "bold " : "") + z + "px Menlo,monospace";
  g.fillStyle = color;
  g.fillText(s, x, y);
  return g.measureText(s).width;
}
function path(pts, color) {
  g.beginPath();
  for (const [x, y] of pts) g.lineTo(x, y);
  g.closePath();
  g.fillStyle = color;
  g.fill();
}
function dot(x, y, r, color) {
  g.beginPath();
  g.arc(x, y, r, 0, 7);
  g.fillStyle = color;
  g.fill();
}
function fade(a, f) {
  if (a <= 0) return;
  g.save();
  g.globalAlpha *= clamp(a);
  f();
  g.restore();
}
function typed(s, t, d) {
  let sum = 0;
  const times = Array.from(
    s,
    (v, i) => (sum += (v === " " ? 1.55 : 1) + 0.45 * Math.sin(i * 12.1)),
  );
  return s.slice(0, times.filter((v) => v <= (sum * t) / d).length);
}
function fish(x, y, dir, k, p, t) {
  const sprite = [
    "     xxx    ",
    "   xxxxxxx  ",
    "x xxooxoxxx ",
    "xxxxooxoxxwx",
    "xxxxooxoxxex",
    "x xxoooxxxx ",
    "   xxxxxxx  ",
    "     xxx    ",
  ];
  g.save();
  g.translate(Math.round(x), Math.round(y));
  g.scale(dir, 1);
  sprite.forEach((row, j) =>
    [...row].forEach((v, i) => {
      if (v !== " ")
        box(
          (i - 6) * k,
          (j - 4) * k + (i < 3 ? Math.round(k * 0.55 * Math.sin(12 * t)) : 0),
          k,
          k,
          v === "e"
            ? ink
            : v === "w" || (v === "o" && p === 0)
              ? "#fff7d9"
              : v === "o"
                ? ["", "#4385dc", "#f8b631", "#bc66be", "#13bda3"][p]
                : ["#ff803f", "#75caff", "#ffe96b", "#ff9acf", "#65f2cc"][p],
        );
    }),
  );
  g.restore();
}
function tank(t) {
  const sky = g.createLinearGradient(0, 0, 0, 400);
  sky.addColorStop(0, "#117690");
  sky.addColorStop(0.55, "#124767");
  sky.addColorStop(1, "#102441");
  box(0, 0, 438, 388, sky);
  for (let i = 0; i < 4; i++)
    path(
      [
        [48 + i * 119, 0],
        [108 + i * 119, 0],
        [15 + i * 119, 249],
        [-65 + i * 119, 249],
      ],
      "#89f9ff0d",
    );
  for (let i = 0; i < 20; i++) {
    const y = 348 - ((i * 61 + t * (18 + (i % 5) * 4)) % 355),
      x = 16 + ((i * 149) % 407) + Math.sin(t * 1.8 + i) * 6;
    box(x, y, (i % 3) + 2, (i % 3) + 2, "#8cebe89a");
  }
  for (let i = 0; i < 15; i++) {
    const x = [
      8, 20, 32, 45, 66, 80, 97, 310, 334, 356, 367, 386, 414, 428, 264,
    ][i];
    for (let j = 0; j < ((i * 7) % 16) + 7; j++)
      box(
        x + Math.round(2 * Math.sin(j * 0.35 + i + t * 1.2)) * 4,
        353 - 6 * j,
        9,
        7,
        ["#157871", "#2ab793", "#3bd5ac"][i % 3],
      );
  }
  for (let i = 0; i < 55; i++) {
    let y = 350 + Math.round(4 * Math.sin(i * 0.15)) * 3;
    box(8 * i, y, 8, 60, "#eaa46b");
    box(8 * i, y, 8, 8, "#ffde94");
    box(8 * i, y + 10 + ((i * 19) % 18), 5, 4, "#c98454");
  }
  const click = 8.6,
    u = t - click,
    dive = ease((u - 0.12) / 1.45) * (1 - ease((u - 1.85) / 1.6));
  const cx = 221,
    cy = 127;
  for (let i = 0; i < 5; i++) {
    const x = 218 + Math.sin(i * 2.21 + t * 0.75) * 154,
      y = 65 + i * 54 + Math.sin(t * 2 + i) * 10;
    const a = (2 * Math.PI * i) / 5;
    const tx = cx + Math.cos(a) * 63,
      ty = cy + 74 + Math.sin(a) * 48;
    fish(
      mix(x, tx, dive),
      mix(y, ty, dive),
      dive > 0.5
        ? tx < cx
          ? 1
          : -1
        : Math.cos(i * 2.21 + t * 0.75) > 0
          ? 1
          : -1,
      i === 0 ? 5 : 4,
      i,
      t + i,
    );
  }
  if (u > 0 && u < 2.05)
    for (let i = 0; i < 6; i++) {
      const dt = u - i * 0.075;
      if (dt > 0 && dt < 1.47)
        box(
          cx + Math.sin(i * 4) * dt * 18,
          cy + Math.min(78, dt * 66),
          6,
          6,
          "#ffdf82",
        );
    }
  if (u > 0 && u < 0.65)
    fade(1 - u / 0.65, () => {
      g.lineWidth = 3;
      g.strokeStyle = "#d9fcff";
      g.beginPath();
      g.arc(cx, cy, 8 + u * 77, 0, 7);
      g.stroke();
    });
  let move = ease((t - 7.3) / 1.25),
    exit = ease((t - 8.82) / 1.14);
  fade(ease((t - 7.2) / 0.25) * (1 - exit), () => {
    g.save();
    g.translate(
      cx + 110 * (1 - move) + 100 * exit,
      cy + 136 * (1 - move) - 33 * Math.sin(Math.PI * move) + 55 * exit,
    );
    g.scale(1 - 0.17 * Math.exp(-u * u * 95), 1 - 0.17 * Math.exp(-u * u * 95));
    path(
      [
        [0, 0],
        [1, 29],
        [8, 22],
        [14, 34],
        [21, 30],
        [15, 18],
        [26, 17],
      ],
      ink,
    );
    path(
      [
        [2, 4],
        [3, 24],
        [9, 18],
        [15, 31],
        [18, 29],
        [12, 16],
        [21, 16],
      ],
      fg,
    );
    g.restore();
  });
}
function frame(t) {
  const k = ease((t - 4.1) / 0.78) * (1 - ease((t - 12.1) / 0.68)),
    x = Math.round(223 - 199 * k);
  box(0, 0, W, H, "#0b0e13");
  box(0, 0, W, 56, "#171c24");
  ["#ff7468", "#ffce5b", "#60d794"].forEach((s, i) =>
    dot(24 + i * 20, 28, 6, s),
  );
  label("localcode", 92, 35, 19, fg, true);
  label("~/aquarium", 224, 35, 17, dim);
  label("Illustrated demo", 771, 35, 17, dim);
  const reset = ease((t - 12.06) / 0.67);
  g.save();
  g.translate(x, 0);
  const start = 1 - ease((t - 2.42) / 0.44) + reset;
  const y = 90 + 198 * start;
  const prompt = "Build a tiny pixel aquarium.";
  box(0, y, 500, 68, "#202632", 10);
  label("›", 15, y + 41, 25, blue, true);
  const w = label(
    reset > 0.55 ? "" : typed(prompt, t - 0.12, 1.94),
    45,
    y + 42,
    22,
  );
  if (t < 2.42 || reset > 0.65) box(47 + w, y + 20, 11, 27, blue);
  fade(start, () => {
    g.save();
    g.translate(184, 146);
    g.scale(1.05, 1.05);
    fish(63, 12 + Math.sin(t * 3) * 5, 1, 7, 0, t);
    dot(129, 2, 5, blue);
    dot(143, -10, 3, blue);
    g.restore();
    label("Qwen 4 35B (Q4)", 5, 389, 17, dim);
  });
  const row = (at, yy, name, thing) =>
    fade(ease((t - at) / 0.23) * (1 - reset), () => {
      const done = t > at + 0.61;
      label(done ? "✓" : "•", 14, yy, 22, done ? mint : blue, true);
      label(name, 47, yy, 19, fg, true);
      label(thing, 156, yy, 18, dim);
    });
  row(2.89, 202, "Write", "index.html");
  row(3.44, 238, "Check", "Canvas rendering");
  fade(ease((t - 4.04) / 0.22) * (1 - reset), () =>
    label("Five fish, swimming locally.", 15, 284, 19),
  );
  const second = "Can I feed them?";
  fade(ease((t - 5.12) / 0.25) * (1 - reset), () => {
    box(0, 309, 500, 58, "#202632", 10);
    label("›", 15, 345, 24, blue, true);
    const u = label(typed(second, t - 5.25, 1.08), 46, 345, 22);
    if (t < 6.57) box(48 + u, 324, 11, 26, blue);
  });
  row(6.6, 409, "Edit", "Click to feed");
  fade(ease((t - 7.4) / 0.26) * (1 - reset), () =>
    label("Try clicking the water.", 15, 454, 19, mint),
  );
  g.restore();
  if (k > 0) {
    g.save();
    g.translate(Math.round(974 - 438 * k), 77);
    box(0, 0, 400, 402, "#253043", 14);
    dot(19, 19, 4, mint);
    label("localhost", 32, 25, 16);
    g.translate(0, 37);
    g.beginPath();
    g.roundRect(0, 0, 400, 365, [0, 0, 14, 14]);
    g.clip();
    g.scale(400 / 438, 365 / 388);
    tank(t);
    g.restore();
  }
}
(async () => {
  for (let i = 0; i < 325; i++) {
    frame(i / 25);
    if (process.argv[2]) {
      if (i % 25 === 0)
        require("fs").writeFileSync(
          process.argv[2] + "/" + i + ".png",
          c.toBuffer("image/png"),
        );
    } else if (!process.stdout.write(g.getImageData(0, 0, W, H).data))
      await once(process.stdout, "drain");
  }
})();
