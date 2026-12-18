"""9:16 story edit for the dab photo: huge 'MASK / OFF' behind the subject, matte cold grade, drifting snow."""
import sys, os, numpy as np
from PIL import Image, ImageDraw, ImageFont, ImageFilter

D = '/tmp/claude-0/s/252635239650/scratchpad/'
SRC = '/root/.claude/uploads/ad7aba37-8924-50c4-a5a3-a6005e7bf8d3/d05ec320-image.jpg'
W, H, FPS, DUR = 1080, 1920, 24, 15.0
ANTON = D + 'fonts/Anton.ttf'

photo = Image.open(SRC).convert('RGB')
mask = Image.open(D + 'dab_mask_u2net_human_seg.png').convert('L')

# ---- crop: fill 9:16 height, centre on the subject incl. the extended arm ----
S = H / photo.height
X0 = int(((509 + 1124) / 2) * S - W / 2)
def fit(im):
    im = im.resize((round(im.width * S), H), Image.LANCZOS)
    return im.crop((X0, 0, X0 + W, H))

def grade(im):
    a = np.asarray(im).astype(np.float32) / 255
    lum = a @ [0.299, 0.587, 0.114]
    a = a * 0.45 + lum[..., None] * 0.55                          # muted colour
    a = np.clip((a - 0.5) * 1.15 + 0.5, 0, 1)                     # contrast
    a = a * [0.93, 0.99, 1.04]                                    # cold
    sh = (1 - lum[..., None]) ** 2
    a = a + sh * np.array([-0.01, 0.015, 0.03])                   # teal shadows
    a = 0.06 + a * 0.9                                            # matte (lifted blacks)
    yy, xx = np.mgrid[0:H, 0:W]
    v = 1 - 0.5 * (((xx - W/2) / (W*0.8))**2 + ((yy - H*0.55) / (H*0.75))**2)
    a *= np.clip(v, 0.45, 1)[..., None]
    return Image.fromarray((np.clip(a, 0, 1) * 255).astype(np.uint8))

BG = grade(fit(photo)).convert('RGBA')
M = fit(mask.convert('RGB')).convert('L').filter(ImageFilter.GaussianBlur(1.0))
PERSON = BG.copy(); PERSON.putalpha(M)

# ---- title layout (two huge condensed rows, same width) ----
_d = ImageDraw.Draw(Image.new('L', (1, 1)))
def row(text, width):
    sz = 200
    while _d.textlength(text, font=ImageFont.truetype(ANTON, sz + 4)) <= width: sz += 4
    return ImageFont.truetype(ANTON, sz)
WORDS = [('MASK', 1.0), ('OFF', 1.7)]                             # (word, fade-in time)
FONTS = [row('MASK', 940), row('OFF', 940)]
TOPS = [215, None]
def text_layer(t):
    lay = Image.new('RGBA', (W, H), (0, 0, 0, 0)); d = ImageDraw.Draw(lay)
    y = TOPS[0]
    for (w, t0), f in zip(WORDS, FONTS):
        k = np.clip((t - t0) / 0.6, 0, 1); k = k * k * (3 - 2 * k)
        top = f.getbbox(w)[1]; hgt = f.getbbox(w)[3] - top
        x = (W - d.textlength(w, font=f)) / 2
        if k > 0:
            d.text((x, y - top), w, font=f, fill=(238, 242, 246, int(232 * k)))
        y += hgt + 26
    # fog veil: fade the very top of the letters into the cloud
    a = np.asarray(lay).copy()
    g = np.clip((np.arange(H) - 180) / 260, 0.55, 1.0)[:, None]
    a[..., 3] = (a[..., 3] * g).astype(np.uint8)
    return Image.fromarray(a)

# ---- snow: deterministic particles, two depths ----
rng = np.random.default_rng(7)
def make_flakes(n, rmin, rmax, vmin, vmax):
    return dict(x=rng.uniform(0, W, n), y=rng.uniform(0, H, n), r=rng.uniform(rmin, rmax, n),
                v=rng.uniform(vmin, vmax, n), ph=rng.uniform(0, 6.28, n), a=rng.uniform(0.35, 0.9, n))
FAR = make_flakes(260, 1.2, 2.6, 28, 60)       # behind the subject
NEAR = make_flakes(55, 3.5, 7.0, 80, 140)      # in front, softer
def snow_layer(fl, t, blur):
    lay = Image.new('RGBA', (W, H), (0, 0, 0, 0)); d = ImageDraw.Draw(lay)
    ys = (fl['y'] + fl['v'] * t) % (H + 40) - 20
    xs = (fl['x'] + 18 * np.sin(t * 0.8 + fl['ph']) + 10 * t) % W
    for x, y, r, a in zip(xs, ys, fl['r'], fl['a']):
        d.ellipse((x - r, y - r, x + r, y + r), fill=(245, 248, 252, int(255 * a)))
    return lay.filter(ImageFilter.GaussianBlur(blur)) if blur else lay

def grain(im, seed, amt=7):
    g = np.random.default_rng(seed).normal(0, amt, (H, W, 1))
    return Image.fromarray(np.clip(np.asarray(im).astype(np.int16) + g.astype(np.int16), 0, 255).astype(np.uint8))

def frame(t, i=0):
    fr = Image.alpha_composite(BG, text_layer(t))
    fr = Image.alpha_composite(fr, snow_layer(FAR, t, 0.6))
    fr = Image.alpha_composite(fr, PERSON)
    fr = Image.alpha_composite(fr, snow_layer(NEAR, t, 2.2))
    z = 1.0 + 0.06 * t / DUR                                       # slow push-in, anchored low
    cw, ch = W / z, H / z
    fr = fr.crop(((W - cw) / 2, (H - ch) * 0.7, (W + cw) / 2, (H - ch) * 0.7 + ch)).resize((W, H), Image.BICUBIC)
    fin = np.clip(t / 0.5, 0, 1)                                  # quick fade from black
    out = grain(fr.convert('RGB'), i)
    if fin < 1: out = Image.blend(Image.new('RGB', (W, H)), out, fin)
    return out

if __name__ == '__main__':
    if sys.argv[1] == 'still':
        frame(6.0, 1).save(D + 'dab_still.png')
    elif sys.argv[1] == 'preview':
        for t in map(float, sys.argv[2:]):
            frame(t, 3).resize((360, 640)).save(D + f'dp_{t}.png')
    else:
        os.makedirs(D + 'df', exist_ok=True)
        n = int(DUR * FPS)
        for i in range(int(sys.argv[2]), min(int(sys.argv[3]), n)):
            frame(i / FPS, i).save(D + f'df/{i:04d}.png')
