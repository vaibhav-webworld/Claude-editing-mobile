import sys, numpy as np
from PIL import Image, ImageDraw, ImageFont, ImageFilter, ImageEnhance

SRC = '/root/.claude/uploads/ad7aba37-8924-50c4-a5a3-a6005e7bf8d3/0b278b97-image.jpg'
D = '/tmp/claude-0/s/252635239650/scratchpad/'
W, H = 1080, 1920
F = '/usr/share/fonts/opentype/inter/'

photo = Image.open(SRC).convert('RGB')
mask = Image.open(D + 'mask.png').convert('L')

def fit(im, zoom=1.0):
    s = H / im.height * zoom
    im = im.resize((round(im.width * s), round(im.height * s)), Image.LANCZOS)
    x = (im.width - W) // 2 - int(40 * zoom)   # nudge so subject sits centred
    y = (im.height - H) // 2
    return im.crop((x, y, x + W, y + H))

def grade(im):
    a = np.asarray(im).astype(np.float32) / 255
    lum = a @ [0.299, 0.587, 0.114]
    a = a * 0.35 + lum[..., None] * 0.65                  # mostly desaturated
    a = a * [0.94, 0.98, 1.06]                            # cold tint
    a = np.clip((a - 0.5) * 1.12 + 0.5 - 0.03, 0, 1)      # contrast
    yy, xx = np.mgrid[0:H, 0:W]
    v = 1 - 0.55 * (((xx - W/2) / (W*0.75))**2 + ((yy - H/2) / (H*0.7))**2)
    a *= np.clip(v, 0.35, 1)[..., None]                   # vignette
    return Image.fromarray((a * 255).astype(np.uint8))

def grain(im, seed, amt=10):
    rng = np.random.default_rng(seed)
    a = np.asarray(im).astype(np.int16) + rng.normal(0, amt, (H, W, 1)).astype(np.int16)
    return Image.fromarray(np.clip(a, 0, 255).astype(np.uint8))

def title_layer(t=1.0):
    """Big stacked title, sits behind the subject. t: 0..1 reveal."""
    lay = Image.new('RGBA', (W, H), (0, 0, 0, 0))
    d = ImageDraw.Draw(lay)
    words = ['NO', 'CHURCH', 'IN THE', 'WILD']
    y = 170
    for i, w in enumerate(words):
        k = np.clip(t * 4 - i, 0, 1)                      # staggered reveal
        if k <= 0:
            y += 250; continue
        size = 300 if len(w) <= 4 else 228
        font = ImageFont.truetype(F + 'InterDisplay-Black.otf', size)
        tw = d.textlength(w, font=font)
        d.text(((W - tw) / 2, y + (1 - k) * 40), w, font=font,
               fill=(240, 244, 250, int(235 * k)))
        y += 250
    return lay

def overlay(im, t=1.0):
    d = ImageDraw.Draw(im)
    small = ImageFont.truetype(F + 'Inter-Medium.otf', 26)
    thin = ImageFont.truetype(F + 'Inter-Light.otf', 22)
    k = int(255 * np.clip(t * 2 - 1, 0, 1))
    c = (235, 238, 244)
    # tiny "now playing" bar at the bottom
    y = 1700
    d.text((80, y), 'NO CHURCH IN THE WILD', font=small, fill=c + (k,))
    d.text((80, y + 40), 'Kanye West, JAY-Z  ·  ft. Frank Ocean', font=thin, fill=c + (int(k*0.7),))
    d.line((80, y + 100, W - 80, y + 100), fill=c + (int(k*0.35),), width=3)
    p = 80 + (W - 160) * (0.12 + 0.3 * t)
    d.line((80, y + 100, p, y + 100), fill=c + (k,), width=3)
    d.ellipse((p - 7, y + 93, p + 7, y + 107), fill=c + (k,))
    # top corner tag
    d.text((80, 90), '— above the clouds', font=thin, fill=c + (int(k*0.75),))
    return im

def frame(t=1.0, zoom=1.0, seed=0):
    bg = grade(fit(photo, zoom)).convert('RGBA')
    m = fit(mask.convert('RGB'), zoom).convert('L').filter(ImageFilter.GaussianBlur(1.2))
    person = bg.copy(); person.putalpha(m)
    out = Image.alpha_composite(bg, title_layer(t))      # text over sky...
    out = Image.alpha_composite(out, person)              # ...person back on top
    out = overlay(out, t).convert('RGB')
    return grain(out, seed)

if __name__ == '__main__':
    if sys.argv[1] == 'still':
        frame().save(D + 'story_still.png')
    else:
        n = 24 * 8
        for i in range(n):
            t = min(1, i / (24 * 3.5))
            frame(t=t, zoom=1.0 + 0.06 * i / n, seed=i).save(D + f'f/{i:04d}.png')
