"""Grow the catalogue from 16 curated listings to 116.

The original sixteen are frozen in `data/raw/seed.json`; everything else is
generated here from compact trait tables. Two properties matter:

1. **Reproducible.** No randomness, no network. Running this twice produces
   byte-identical files, so eval numbers are comparable across runs.
2. **Labelled by construction.** Because every product is a set of traits, the
   gold answers in `scripts/expand_queries.py` can be derived by filtering
   instead of hand-labelled --- and a filter cannot disagree with itself.

The generated half is synthetic. Product names and specs are plausible but not
authoritative; the point is a corpus large enough that Recall@k means something.

    python scripts/expand_catalog.py
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from catalog_copilot.extract import slugify  # noqa: E402

RAW = ROOT / "data/raw"
REFERENCE = ROOT / "data/reference"

TAILS = [
    "A solid pick for {use}.",
    "Built with {use} in mind.",
    "Popular with {use}.",
    "Suits {use} and similar buyers.",
    "Aimed squarely at {use}.",
]

# --- trait tables ----------------------------------------------------------- #
# Every row is one product. Columns are documented per category; prices are USD.

HEADPHONES = [
    # brand, model, price, form, anc, battery_h, weight_g, colour, use
    ("Sony", "WH-CH720N", 149.99, "over-ear", "light", 35, 192, "black", "commuters"),
    ("Bose", "QuietComfort SE", 249.00, "over-ear", "strong", 24, 240, "white", "travellers"),
    ("Sennheiser", "Momentum 4", 299.95, "over-ear", "strong", 60, 293, "graphite", "travellers"),
    ("Apple", "AirPods Max", 549.00, "over-ear", "strong", 20, 385, "silver", "open offices"),
    ("JBL", "Tune 520BT", 49.95, "on-ear", "none", 57, 160, "blue", "students"),
    ("Anker", "Soundcore Space One", 99.99, "over-ear", "light", 40, 260, "black", "commuters"),
    ("Sony", "WF-C700N", 119.99, "in-ear", "light", 15, 46, "black", "runners"),
    ("Beats", "Studio Pro", 349.99, "over-ear", "strong", 40, 260, "navy", "creators"),
    ("Sennheiser", "HD 599", 179.95, "over-ear", "none", 0, 250, "brown", "home listening"),
    ("Nothing", "Ear (a)", 99.00, "in-ear", "light", 9, 51, "white", "commuters"),
]

LAPTOPS = [
    # brand, model, price, screen_in, weight_kg, ram_gb, storage_gb, cpu, battery_h, use
    ("Apple", "MacBook Air 13 (M3)", 1099.00, 13.6, 1.24, 16, 512, "Apple M3", 18, "students"),
    ("Dell", "XPS 13 Plus", 1299.99, 13.4, 1.26, 32, 1024, "Intel Core Ultra 7", 12, "developers"),
    ("Lenovo", "ThinkPad X1 Carbon Gen 12", 1649.00, 14.0, 1.09, 32, 512, "Intel Core Ultra 5", 15, "business travellers"),
    ("Asus", "Zenbook 14 OLED", 899.99, 14.0, 1.28, 16, 512, "AMD Ryzen 7", 14, "students"),
    ("Apple", "MacBook Pro 14 (M3 Pro)", 1999.00, 14.2, 1.61, 18, 512, "Apple M3 Pro", 17, "video editors"),
    ("Acer", "Aspire 5", 549.99, 15.6, 1.78, 8, 256, "Intel Core i5", 8, "students"),
    ("HP", "Spectre x360 14", 1449.99, 13.5, 1.36, 16, 1024, "Intel Core Ultra 7", 13, "designers"),
    ("Framework", "Laptop 13", 1049.00, 13.5, 1.30, 16, 512, "AMD Ryzen 5", 11, "developers"),
    ("MSI", "Raider GE78", 2499.00, 17.0, 3.10, 32, 2048, "Intel Core i9", 6, "gamers"),
    ("Microsoft", "Surface Laptop Go 3", 799.99, 12.4, 1.13, 8, 256, "Intel Core i5", 10, "students"),
]

CAMERAS = [
    # brand, model, price, sensor, mp, ibis, video, weight_g, use
    ("Fujifilm", "X-T5", 1699.00, "aps-c", 40, "yes", "6k", 557, "street photography"),
    ("Canon", "EOS R8", 1499.00, "full-frame", 24, "no", "4k60", 461, "hybrid shooters"),
    ("Sony", "A7 IV", 2499.00, "full-frame", 33, "yes", "4k60", 659, "hybrid shooters"),
    ("Nikon", "Z50 II", 909.00, "aps-c", 21, "no", "4k30", 495, "travellers"),
    ("OM System", "OM-5", 1199.00, "m43", 20, "yes", "4k30", 414, "hikers"),
    ("Panasonic", "Lumix S5 II", 1999.00, "full-frame", 24, "yes", "6k", 740, "video work"),
    ("Fujifilm", "X100VI", 1599.00, "aps-c", 40, "yes", "6k", 521, "street photography"),
    ("Canon", "EOS R50", 679.00, "aps-c", 24, "no", "4k30", 375, "beginners"),
    ("Sony", "ZV-E10 II", 998.00, "aps-c", 26, "no", "4k60", 377, "vloggers"),
    ("Nikon", "Z6 III", 2499.00, "full-frame", 24, "yes", "6k", 760, "hybrid shooters"),
]

COFFEE = [
    # brand, model, price, kind, grinder, pressure_bar, cups, milk, use
    ("Breville", "Barista Express", 699.95, "espresso", "built-in", 9, 2, "wand", "home baristas"),
    ("Fellow", "Ode Brew Grinder Gen 2", 365.00, "grinder", "built-in", 0, 0, "none", "pour-over brewing"),
    ("De'Longhi", "Dedica Arte", 299.00, "espresso", "none", 15, 1, "wand", "small kitchens"),
    ("Gaggia", "Classic Evo", 499.00, "espresso", "none", 9, 1, "wand", "home baristas"),
    ("Technivorm", "Moccamaster KBGV", 349.00, "drip", "none", 0, 10, "none", "office kitchens"),
    ("Hario", "V60 Ceramic", 25.00, "pour_over", "none", 0, 1, "none", "pour-over brewing"),
    ("Baratza", "Encore ESP", 199.00, "grinder", "built-in", 0, 0, "none", "espresso grinding"),
    ("Breville", "Bambino Plus", 499.95, "espresso", "none", 9, 1, "auto", "small kitchens"),
    ("Philips", "3200 LatteGo", 549.00, "espresso", "built-in", 15, 2, "auto", "busy mornings"),
    ("OXO", "Brew 8-Cup", 199.95, "drip", "none", 0, 8, "none", "office kitchens"),
]

SHOES = [
    # brand, model, price, cushion, drop_mm, weight_g, terrain, support, use
    ("Hoka", "Clifton 9", 145.00, "max", 5, 250, "road", "neutral", "recovery runs"),
    ("Nike", "Pegasus 41", 140.00, "neutral", 10, 277, "road", "neutral", "daily training"),
    ("Brooks", "Ghost 16", 140.00, "neutral", 12, 269, "road", "neutral", "daily training"),
    ("Asics", "Gel-Nimbus 26", 160.00, "max", 8, 290, "road", "neutral", "long runs"),
    ("Saucony", "Endorphin Speed 4", 170.00, "firm", 8, 224, "road", "neutral", "tempo runs"),
    ("New Balance", "Fresh Foam 1080v13", 165.00, "max", 6, 269, "road", "neutral", "long runs"),
    ("Hoka", "Speedgoat 6", 155.00, "max", 5, 278, "trail", "neutral", "technical trails"),
    ("Brooks", "Adrenaline GTS 24", 140.00, "neutral", 12, 283, "road", "stability", "overpronators"),
    ("Nike", "Vaporfly 3", 250.00, "firm", 8, 196, "road", "neutral", "race day"),
    ("Altra", "Lone Peak 8", 150.00, "max", 0, 295, "trail", "neutral", "ultra trails"),
]

BACKPACKS = [
    # brand, model, price, capacity_l, laptop_in, weight_kg, waterproof, style, use
    ("Peak Design", "Everyday Backpack 20L", 279.95, 20, 16, 1.6, "no", "camera", "photographers"),
    ("Osprey", "Talon 22", 150.00, 22, 0, 0.9, "no", "hiking", "day hikers"),
    ("Fjallraven", "Kanken Classic", 90.00, 16, 13, 0.3, "no", "daypack", "students"),
    ("Osprey", "Farpoint 40", 185.00, 40, 15, 1.5, "no", "travel", "carry-on travellers"),
    ("Patagonia", "Black Hole 25L", 149.00, 25, 15, 0.7, "yes", "daypack", "commuters"),
    ("Peak Design", "Travel Backpack 45L", 299.95, 45, 16, 2.1, "yes", "travel", "carry-on travellers"),
    ("Bellroy", "Classic Backpack", 179.00, 20, 16, 0.9, "no", "daypack", "commuters"),
    ("Thule", "EnRoute 26L", 129.95, 26, 15, 1.0, "no", "commuter", "commuters"),
    ("Lowe Alpine", "AirZone Trek 35", 145.00, 35, 0, 1.3, "no", "hiking", "day hikers"),
    ("Aer", "Travel Pack 3", 249.00, 35, 16, 1.9, "yes", "travel", "carry-on travellers"),
]

MONITORS = [
    # brand, model, price, size_in, resolution, panel, refresh_hz, usbc, nits, use
    ("LG", "UltraFine 27UP850", 699.00, 27, "4k", "ips", 60, "yes", 400, "Mac users"),
    ("Dell", "UltraSharp U2723QE", 579.00, 27, "4k", "ips", 60, "yes", 400, "office work"),
    ("Apple", "Studio Display", 1599.00, 27, "5k", "ips", 60, "yes", 600, "Mac users"),
    ("Samsung", "Odyssey G7", 699.00, 28, "4k", "ips", 144, "no", 400, "gamers"),
    ("LG", "27GP850", 399.00, 27, "1440p", "ips", 180, "no", 400, "gamers"),
    ("BenQ", "PD2705U", 549.00, 27, "4k", "ips", 60, "yes", 350, "designers"),
    ("Asus", "ProArt PA279CV", 469.00, 27, "4k", "ips", 60, "yes", 400, "designers"),
    ("Dell", "S2722QC", 349.00, 27, "4k", "ips", 60, "yes", 350, "office work"),
    ("Samsung", "ViewFinity S9", 1299.00, 27, "5k", "ips", 60, "yes", 600, "designers"),
    ("Gigabyte", "M32U", 649.00, 32, "4k", "ips", 144, "yes", 400, "gamers"),
]

KEYBOARDS = [
    # brand, model, price, layout, switch, wireless, hotswap, case, use
    ("Keychron", "Q1 Pro", 199.00, "75", "tactile", "yes", "yes", "aluminium", "developers"),
    ("Keychron", "K2", 89.00, "75", "tactile", "yes", "no", "plastic", "students"),
    ("HHKB", "Professional Hybrid", 329.00, "60", "tactile", "yes", "no", "plastic", "programmers"),
    ("Ducky", "One 3 TKL", 129.00, "tkl", "linear", "no", "yes", "plastic", "gamers"),
    ("Glorious", "GMMK Pro", 169.00, "75", "linear", "no", "yes", "aluminium", "enthusiasts"),
    ("Logitech", "MX Mechanical", 169.99, "full", "tactile", "yes", "no", "plastic", "office work"),
    ("NuPhy", "Air75 V2", 119.00, "75", "linear", "yes", "yes", "aluminium", "travellers"),
    ("Wooting", "60HE", 175.00, "60", "linear", "no", "no", "plastic", "gamers"),
    ("Royal Kludge", "RK84", 59.99, "75", "linear", "yes", "yes", "plastic", "students"),
    ("Apple", "Magic Keyboard", 99.00, "60", "scissor", "yes", "no", "aluminium", "Mac users"),
]

WATCHES = [
    # brand, model, price, gps, battery_days, sport, display, atm, use
    ("Garmin", "Forerunner 265", 449.99, "yes", 13, "running", "amoled", 5, "runners"),
    ("Apple", "Watch Series 10", 399.00, "yes", 2, "general", "oled", 5, "iPhone owners"),
    ("Garmin", "Fenix 8", 999.00, "yes", 16, "triathlon", "amoled", 10, "triathletes"),
    ("Coros", "Pace 3", 229.00, "yes", 24, "running", "mip", 5, "runners"),
    ("Samsung", "Galaxy Watch 7", 299.00, "yes", 2, "general", "amoled", 5, "Android owners"),
    ("Garmin", "Instinct 2X", 449.00, "yes", 40, "hiking", "mip", 10, "hikers"),
    ("Polar", "Vantage V3", 599.00, "yes", 8, "triathlon", "amoled", 5, "triathletes"),
    ("Garmin", "Venu 3S", 449.00, "yes", 10, "general", "amoled", 5, "casual athletes"),
    ("Amazfit", "Bip 5", 89.00, "yes", 10, "general", "lcd", 3, "budget buyers"),
    ("Suunto", "Race", 449.00, "yes", 12, "triathlon", "amoled", 10, "triathletes"),
]

SPEAKERS = [
    # brand, model, price, kind, power_w, multiroom, battery_h, inputs, use
    ("Sonos", "Era 100", 249.00, "multiroom", 25, "yes", 0, "wifi", "living rooms"),
    ("JBL", "Charge 5", 179.95, "portable", 40, "no", 20, "bluetooth", "outdoor trips"),
    ("Sonos", "Move 2", 449.00, "portable", 30, "yes", 24, "wifi", "garden parties"),
    ("Marshall", "Emberton III", 169.99, "portable", 20, "no", 32, "bluetooth", "travel"),
    ("Amazon", "Echo Studio", 199.99, "multiroom", 30, "yes", 0, "wifi", "smart homes"),
    ("Bose", "SoundLink Flex", 149.00, "portable", 12, "no", 12, "bluetooth", "outdoor trips"),
    ("Apple", "HomePod mini", 99.00, "multiroom", 0, "yes", 0, "wifi", "Apple households"),
    ("Anker", "Soundcore Motion 300", 79.99, "portable", 30, "no", 13, "bluetooth", "students"),
    ("Sonos", "Era 300", 449.00, "multiroom", 40, "yes", 0, "wifi", "living rooms"),
    ("Ultimate Ears", "Wonderboom 4", 99.99, "portable", 10, "no", 14, "bluetooth", "outdoor trips"),
]


# --- builders --------------------------------------------------------------- #
# Each returns (product dict, raw listing text). The raw text is deliberately
# messier than the product: that is what the extraction stage is for.

def _tail(index: int, use: str) -> str:
    return TAILS[index % len(TAILS)].format(use=use)


def _price_variant(index: int, price: float) -> str:
    options = [
        f"Price: ${price:,.2f}.",
        f"RRP ${price:,.2f}.",
        f"Costs ${price:,.2f}.",
        f"Selling at ${price:,.2f} USD.",
    ]
    return options[index % len(options)]


def _base(brand, model, category, price, attributes, features, use):
    name = f"{brand} {model}"
    return name, attributes, features


def build_headphones(row, index):
    brand, model, price, form, anc, battery, weight, colour, use = row
    if battery == 0:
        battery_text = "no battery, wired only"
        summary = (
            f"{brand} {model} are {form} wired headphones with no noise cancelling. "
            f"A {weight} g open-back build with a detachable cable."
        )
        features = [f"{form} open-back", "detachable cable", f"{weight} g"]
    else:
        anc_text = {"none": "no", "light": "light", "strong": "strong"}[anc]
        summary = (
            f"{brand} {model} are wireless {form} headphones with {anc_text} noise cancelling, "
            f"{battery} hours of playback and a {weight} g build in {colour}."
        )
        features = [f"{anc} ANC", f"{battery}-hour battery", f"{weight} g", f"{form} fit"]
    summary += " " + _tail(index, use)
    attributes = {
        "form": form,
        "anc": anc,
        "battery_h": str(battery),
        "weight_g": str(weight),
        "colour": colour,
        "wireless": "no" if battery == 0 else "yes",
    }
    raw = (
        f"{brand} {model} - wireless {form} headphones. "
        f"ANC: {anc}. Battery {battery} h. Weight {weight} g. Colour: {colour}. "
        f"{_price_variant(index, price)} Best for {use}."
    )
    return brand, model, price, "headphones", summary, features, attributes, use, raw


def build_laptops(row, index):
    brand, model, price, screen, weight, ram, storage, cpu, battery, use = row
    summary = (
        f"{brand} {model}: a {screen}-inch laptop at {weight} kg with {cpu}, "
        f"{ram} GB of memory, {storage} GB of storage and {battery} hours of battery life."
    )
    summary += " " + _tail(index, use)
    features = [f"{ram} GB RAM", f"{storage} GB SSD", f"{battery}-hour battery", f"{weight} kg"]
    attributes = {
        "screen_in": f"{screen}",
        "weight_kg": f"{weight}",
        "ram_gb": str(ram),
        "storage_gb": str(storage),
        "cpu": cpu,
        "battery_h": str(battery),
    }
    raw = (
        f"{brand} {model}. {screen}\" display, {cpu}, {ram} GB RAM, {storage} GB SSD, "
        f"{battery} h battery, {weight} kg. {_price_variant(index, price)} For {use}."
    )
    return brand, model, price, "laptop", summary, features, attributes, use, raw


def build_cameras(row, index):
    brand, model, price, sensor, mp, ibis, video, weight, use = row
    stabilised = "in-body stabilisation" if ibis == "yes" else "no in-body stabilisation"
    summary = (
        f"{brand} {model} is a {sensor} mirrorless camera with a {mp} megapixel sensor, "
        f"{stabilised} and {video} video, weighing {weight} g."
    )
    summary += " " + _tail(index, use)
    features = [f"{sensor} sensor", f"{mp} MP", f"{video} video", "IBIS" if ibis == "yes" else "lens IS only"]
    attributes = {
        "sensor": sensor,
        "megapixels": str(mp),
        "ibis": ibis,
        "video": video,
        "weight_g": str(weight),
    }
    raw = (
        f"{brand} {model} mirrorless. {sensor} {mp}MP. IBIS: {ibis}. "
        f"Video up to {video}. {weight} g body only. {_price_variant(index, price)} Great for {use}."
    )
    return brand, model, price, "camera", summary, features, attributes, use, raw


def build_coffee(row, index):
    brand, model, price, kind, grinder, pressure, cups, milk, use = row
    kind_text = kind.replace("_", "-")
    if kind == "grinder":
        summary = (
            f"{brand} {model} is a standalone burr grinder for {use}, with 40 grind settings "
            f"and a 250 g hopper."
        )
        features = ["40 grind settings", "250 g hopper", "burr grinder"]
    else:
        grinder_text = "a built-in grinder" if grinder == "built-in" else "no grinder"
        pressure_text = f"{pressure} bar" if pressure else "gravity fed"
        summary = (
            f"{brand} {model} is a {kind_text} machine with {grinder_text}, {pressure_text} "
            f"extraction and capacity for {cups} cups."
        )
        features = [kind_text, grinder_text, f"{cups} cups"]
    summary += " " + _tail(index, use)
    attributes = {
        "kind": kind,
        "grinder": grinder,
        "pressure_bar": str(pressure),
        "cups": str(cups),
        "milk": milk,
    }
    raw = (
        f"{brand} {model}. {kind_text.replace('-', ' ')}, grinder: {grinder}, "
        f"{pressure} bar, {cups} cup capacity, milk: {milk}. "
        f"{_price_variant(index, price)} Suited to {use}."
    )
    return brand, model, price, "coffee_maker", summary, features, attributes, use, raw


def build_shoes(row, index):
    brand, model, price, cushion, drop, weight, terrain, support, use = row
    summary = (
        f"{brand} {model} are {terrain} running shoes with {cushion} cushioning, "
        f"a {drop} mm drop and a {weight} g weight."
    )
    summary += " " + _tail(index, use)
    features = [f"{cushion} cushioning", f"{drop} mm drop", f"{weight} g", f"{terrain} outsole"]
    attributes = {
        "cushion": cushion,
        "drop_mm": str(drop),
        "weight_g": str(weight),
        "terrain": terrain,
        "support": support,
    }
    raw = (
        f"{brand} {model} running shoe - {terrain}, {cushion} cushion, {drop}mm drop, "
        f"{weight}g, {support} support. {_price_variant(index, price)} Best for {use}."
    )
    return brand, model, price, "running_shoes", summary, features, attributes, use, raw


def build_backpacks(row, index):
    brand, model, price, capacity, laptop, weight, waterproof, style, use = row
    laptop_text = f"a {laptop}-inch laptop sleeve" if laptop else "no laptop sleeve"
    weather = "waterproof fabric" if waterproof == "yes" else "water-resistant fabric"
    summary = (
        f"{brand} {model} is a {capacity} litre {style} backpack weighing {weight} kg, "
        f"with {laptop_text} and {weather}."
    )
    summary += " " + _tail(index, use)
    features = [f"{capacity} L", laptop_text, weather, f"{weight} kg"]
    attributes = {
        "capacity_l": str(capacity),
        "laptop_in": str(laptop),
        "weight_kg": str(weight),
        "waterproof": waterproof,
        "style": style,
    }
    raw = (
        f"{brand} {model} backpack. {capacity}L, laptop sleeve up to {laptop}\", "
        f"{weight} kg, waterproof: {waterproof}, style: {style}. "
        f"{_price_variant(index, price)} For {use}."
    )
    return brand, model, price, "backpack", summary, features, attributes, use, raw


def build_monitors(row, index):
    brand, model, price, size, resolution, panel, refresh, usbc, nits, use = row
    port = "USB-C with 90 W power delivery" if usbc == "yes" else "no USB-C"
    summary = (
        f"{brand} {model} is a {size}-inch {resolution} {panel} monitor at {refresh} Hz "
        f"and {nits} nits, with {port}."
    )
    summary += " " + _tail(index, use)
    features = [f"{size}-inch", resolution.upper(), f"{refresh} Hz", "USB-C" if usbc == "yes" else "HDMI/DP only"]
    attributes = {
        "size_in": str(size),
        "resolution": resolution,
        "panel": panel,
        "refresh_hz": str(refresh),
        "usbc": usbc,
        "nits": str(nits),
    }
    raw = (
        f"{brand} {model} monitor. {size}\" {resolution} {panel} {refresh}Hz, "
        f"{nits} nits, USB-C: {usbc}. {_price_variant(index, price)} Popular with {use}."
    )
    return brand, model, price, "monitor", summary, features, attributes, use, raw


def build_keyboards(row, index):
    brand, model, price, layout, switch, wireless, hotswap, case, use = row
    size_word = {"60": "60 percent", "75": "75 percent", "tkl": "tenkeyless", "full": "full size"}[layout]
    summary = (
        f"{brand} {model} is a {size_word} mechanical keyboard with {switch} switches "
        f"in a {case} case."
    )
    summary += " " + _tail(index, use)
    features = [f"{switch} switches", f"{case} case", "hot-swappable" if hotswap == "yes" else "soldered"]
    attributes = {
        "layout": layout,
        "switch": switch,
        "wireless": wireless,
        "hotswap": hotswap,
        "case": case,
    }
    raw = (
        f"{brand} {model} keyboard, {size_word}, {switch} switches, {case} case, "
        f"wireless: {wireless}, hotswap: {hotswap}. {_price_variant(index, price)} For {use}."
    )
    return brand, model, price, "keyboard", summary, features, attributes, use, raw


def build_watches(row, index):
    brand, model, price, gps, battery, sport, display, atm, use = row
    gps_text = "GPS" if gps == "yes" else "no GPS"
    summary = (
        f"{brand} {model} is a {sport} smartwatch with {gps_text}, a {display} display, "
        f"{battery} days of battery life and {atm} ATM water resistance."
    )
    summary += " " + _tail(index, use)
    features = [gps_text, f"{battery}-day battery", f"{display} display", f"{atm} ATM"]
    attributes = {
        "gps": gps,
        "battery_days": str(battery),
        "sport": sport,
        "display": display,
        "atm": str(atm),
    }
    raw = (
        f"{brand} {model} watch. {sport} focus, GPS: {gps}, {display}, "
        f"{battery} day battery, {atm} ATM. {_price_variant(index, price)} Made for {use}."
    )
    return brand, model, price, "smartwatch", summary, features, attributes, use, raw


def build_speakers(row, index):
    brand, model, price, kind, power, multiroom, battery, inputs, use = row
    battery_text = f"{battery} hours of battery" if battery else "mains power only"
    summary = (
        f"{brand} {model} is a {kind} speaker delivering {power} W over {inputs}, "
        f"with {battery_text}."
    )
    summary += " " + _tail(index, use)
    features = [f"{power} W", inputs, "multi-room audio" if multiroom == "yes" else "single speaker"]
    attributes = {
        "kind": kind,
        "power_w": str(power),
        "multiroom": multiroom,
        "battery_h": str(battery),
        "inputs": inputs,
    }
    raw = (
        f"{brand} {model} speaker. {kind}, {power}W, {inputs}, multiroom: {multiroom}, "
        f"battery {battery}h. {_price_variant(index, price)} Good for {use}."
    )
    return brand, model, price, "speaker", summary, features, attributes, use, raw


BUILDERS = [
    (HEADPHONES, build_headphones),
    (LAPTOPS, build_laptops),
    (CAMERAS, build_cameras),
    (COFFEE, build_coffee),
    (SHOES, build_shoes),
    (BACKPACKS, build_backpacks),
    (MONITORS, build_monitors),
    (KEYBOARDS, build_keyboards),
    (WATCHES, build_watches),
    (SPEAKERS, build_speakers),
]


def main() -> None:
    seed = json.loads((RAW / "seed.json").read_text(encoding="utf-8"))
    seed_products = json.loads((ROOT / "data/reference/seed_products.json").read_text(encoding="utf-8"))

    listings = list(seed)
    products = list(seed_products)

    index = 0
    taken = {p["id"] for p in products}
    skipped = 0
    for rows, build in BUILDERS:
        for row in rows:
            brand, model, price, category, summary, features, attributes, use, raw = build(row, index)
            slug = slugify(f"{brand} {model}")
            if slug in taken:
                # The curated seed already has this product; it wins, because its
                # listing is hand-written and its extraction was a real LLM run.
                skipped += 1
                continue
            taken.add(slug)
            index += 1
            source_id = f"src-{len(listings) + 1:03d}"
            listings.append(
                {
                    "source_id": source_id,
                    "raw_text": raw,
                    "image_paths": [f"data/raw/images/{source_id}.png"],
                }
            )
            products.append(
                {
                    "id": slug,
                    "source_id": source_id,
                    "name": f"{brand} {model}",
                    "brand": brand,
                    "category": category,
                    "price_usd": price,
                    "summary": summary,
                    "features": features,
                    "attributes": attributes,
                    "audience": [use],
                    "use_cases": [use],
                    "image_paths": [f"data/raw/images/{source_id}.png"],
                }
            )

    ids = [p["id"] for p in products]
    assert len(ids) == len(set(ids)), "duplicate product ids"
    assert len(listings) == len(products)

    RAW.mkdir(parents=True, exist_ok=True)
    REFERENCE.mkdir(parents=True, exist_ok=True)
    (RAW / "products.json").write_text(json.dumps(listings, indent=2, ensure_ascii=False), encoding="utf-8")
    (REFERENCE / "products.json").write_text(json.dumps(products, indent=2, ensure_ascii=False), encoding="utf-8")

    print(f"wrote {len(listings)} listings -> data/raw/products.json")
    print(f"wrote {len(products)} reference products -> data/reference/products.json")
    print(f"  skipped {skipped} generated rows that duplicated a curated seed product")
    by_category: dict[str, int] = {}
    for product in products:
        by_category[product["category"]] = by_category.get(product["category"], 0) + 1
    print("  " + ", ".join(f"{k}={v}" for k, v in sorted(by_category.items())))


if __name__ == "__main__":
    main()
