"""Generate the made-up Saathi Mart dataset.

Creates:
  data/saathi.db      SQLite DB (customers, orders, order_items, refunds) - 500+ rows
  data/kb/KB-XXX.md   32 help articles (some in Hinglish)

Random rows give volume; a block of hand-made "fixture" rows (C2xx / O2xxx / R05xx)
backs the 20 eval cases so their expected answers can be worked out by hand.

Usage: python scripts/make_data.py [--db data/saathi.db] [--docs data/kb]
"""
from __future__ import annotations

import argparse
import random
import sqlite3
from datetime import datetime, timedelta, timezone
from pathlib import Path

IST = timezone(timedelta(hours=5, minutes=30))
SEED = 7

# sku, name, perishable, price
CATALOG = [
    ("MLK-1L", "Amul Taaza Milk 1L", 1, 68), ("EGG-12", "Farm Eggs (12)", 1, 96),
    ("PNR-200", "Paneer 200g", 1, 90), ("CRD-400", "Dahi (Curd) 400g", 1, 45),
    ("BRD-WW", "Whole Wheat Bread", 1, 45), ("BTR-100", "Amul Butter 100g", 1, 56),
    ("TOM-1K", "Tomatoes 1kg", 1, 40), ("ONI-2K", "Onions 2kg", 1, 70),
    ("BAN-6", "Bananas (6)", 1, 60), ("APL-1K", "Shimla Apples 1kg", 1, 180),
    ("CHK-500", "Chicken Curry Cut 500g", 1, 240), ("SPN-250", "Palak (Spinach) 250g", 1, 30),
    ("RIC-5K", "India Gate Basmati Rice 5kg", 0, 620), ("ATA-10", "Aashirvaad Atta 10kg", 0, 480),
    ("DAL-1K", "Toor Dal 1kg", 0, 160), ("OIL-1L", "Fortune Sunflower Oil 1L", 0, 155),
    ("OLV-5L", "Figaro Olive Oil 5L", 0, 2100), ("DRY-BOX", "Premium Dry Fruits Box 1kg", 0, 1800),
    ("SRF-1K", "Surf Excel 1kg", 0, 230), ("TPT-150", "Colgate Toothpaste 150g", 0, 95),
    ("CHP-50", "Lays Chips 50g", 0, 20), ("TEA-500", "Tata Tea Gold 500g", 0, 290),
    ("COF-200", "Nescafe Classic 200g", 0, 520), ("SUG-1K", "Sugar 1kg", 0, 48),
    ("SLT-1K", "Tata Salt 1kg", 0, 28), ("BIS-PK", "Parle-G Biscuits Family Pack", 0, 50),
    ("JAR-1L", "Borosil Glass Jar 1L", 0, 300), ("SHM-340", "Dove Shampoo 340ml", 0, 375),
    ("DTW-500", "Dettol Handwash 500ml", 0, 99), ("NOD-4", "Maggi Noodles (4 pack)", 0, 56),
]
SKU = {c[0]: c for c in CATALOG}

FIRST = ["Aarav", "Priya", "Rahul", "Sneha", "Vikram", "Ananya", "Rohan", "Pooja", "Amit", "Neha",
         "Siddharth", "Kavya", "Arjun", "Meera", "Karan", "Isha", "Nikhil", "Riya", "Aditya", "Tanvi",
         "Omkar", "Shruti", "Yash", "Gauri", "Pranav", "Aditi", "Sahil", "Mansi", "Harsh", "Diya"]
LAST = ["Sharma", "Patil", "Deshmukh", "Kulkarni", "Joshi", "Verma", "Gupta", "Shinde", "Pawar",
        "Iyer", "Nair", "Mehta", "Jadhav", "Kale", "Bhosale", "Reddy", "Singh", "Chavan"]


def ts(d: datetime) -> str:
    return d.astimezone(IST).isoformat(timespec="seconds")


def dt(s: str) -> datetime:
    return datetime.fromisoformat(s)


def build_rows():
    rng = random.Random(SEED)
    customers, orders, items, refunds = [], [], [], []

    # ---------- random volume ----------
    for i in range(1, 151):
        tier = rng.choices(["gold", "silver", "standard"], [0.2, 0.3, 0.5])[0]
        valid = None
        if tier != "standard":
            valid = (datetime(2026, 6, 1) + timedelta(days=rng.randint(0, 400))).date().isoformat()
        customers.append((f"C{i:03d}", f"{rng.choice(FIRST)} {rng.choice(LAST)}", tier, valid))

    start = datetime(2026, 10, 15, 7, 0, tzinfo=IST)
    for n in range(1001, 1301):
        cid = f"C{rng.randint(1, 150):03d}"
        status = rng.choices(["delivered", "cancelled", "out_for_delivery"], [0.88, 0.08, 0.04])[0]
        delivered = None
        if status == "delivered":
            delivered = ts(start + timedelta(minutes=rng.randint(0, 47 * 24 * 60)))
        picks = rng.sample(CATALOG, rng.randint(1, 4))
        subtotal = 0
        for sku, name, per, price in picks:
            qty = rng.randint(1, 3)
            subtotal += qty * price
            items.append((f"O{n}", sku, name, per, qty, price))
        coupon = rng.choice([0, 0, 0, 25, 50, 75, 100]) if subtotal > 200 else 0
        fee = 0 if subtotal >= 499 else rng.choice([25, 30, 35])
        orders.append((f"O{n}", cid, delivered, status, coupon, fee))

    delivered_orders = [o for o in orders if o[3] == "delivered"]
    for r in range(1, 91):
        o = rng.choice(delivered_orders)
        created = dt(o[2]) + timedelta(hours=rng.randint(2, 70))
        refunds.append((f"R{r:04d}", o[0], float(rng.choice([45, 60, 90, 120, 155, 230, 300, 480]),), ts(created)))

    # ---------- hand-made fixtures used by eval cases (as_of = 2026-12-01T10:00:00+05:30) ----------
    customers += [
        ("C201", "Priya Sharma", "standard", None),
        ("C202", "Rahul Verma", "gold", "2027-03-31"),
        ("C203", "Sneha Kulkarni", "silver", "2027-01-31"),
        ("C204", "Arjun Patil", "standard", None),
        ("C205", "Meera Iyer", "gold", "2026-11-15"),       # gold expired before as_of
        ("C206", "Karan Mehta", "silver", "2027-05-01"),
        ("C207", "Isha Joshi", "standard", None),
        ("C208", "Nikhil Shinde", "standard", None),
        ("C209", "Tanvi Deshmukh", "gold", "2026-12-01"),    # valid exactly on as_of date
    ]

    def fx(oid, cid, delivered, status, coupon, fee, lines):
        orders.append((oid, cid, delivered, status, coupon, fee))
        for sku, qty in lines:
            _, name, per, price = SKU[sku]
            items.append((oid, sku, name, per, qty, price))

    fx("O2001", "C201", "2026-11-30T19:00:00+05:30", "delivered", 100, 30, [("MLK-1L", 2), ("EGG-12", 1), ("RIC-5K", 1)])
    fx("O2002", "C202", "2026-11-29T12:00:00+05:30", "delivered", 0, 25, [("PNR-200", 1), ("ATA-10", 1), ("DAL-1K", 2)])
    fx("O2003", "C203", "2026-11-28T08:00:00+05:30", "delivered", 0, 30, [("CRD-400", 2), ("BIS-PK", 1)])
    fx("O2004", "C203", "2026-11-26T18:00:00+05:30", "delivered", 42, 30, [("SRF-1K", 1), ("TPT-150", 2)])
    fx("O2005", "C204", "2026-11-20T11:00:00+05:30", "delivered", 0, 0, [("TEA-500", 1), ("COF-200", 1)])
    fx("O2006", "C204", "2026-11-30T21:00:00+05:30", "delivered", 20, 35, [("TOM-1K", 1), ("ONI-2K", 1), ("BRD-WW", 1)])
    fx("O2007", "C205", "2026-11-30T10:00:00+05:30", "delivered", 300, 0, [("OLV-5L", 2), ("DRY-BOX", 1)])
    fx("O2008", "C206", "2026-11-04T09:00:00+05:30", "delivered", 0, 30, [("APL-1K", 1)])
    fx("O2009", "C206", "2026-11-14T09:00:00+05:30", "delivered", 0, 30, [("CHK-500", 1)])
    fx("O2010", "C206", "2026-11-24T09:00:00+05:30", "delivered", 0, 30, [("SPN-250", 2), ("EGG-12", 1)])
    fx("O2011", "C206", "2026-11-30T18:00:00+05:30", "delivered", 0, 30, [("BAN-6", 1), ("SUG-1K", 1)])
    fx("O2012", "C207", "2026-11-27T13:00:00+05:30", "delivered", 0, 30, [("OIL-1L", 1), ("NOD-4", 2)])
    fx("O2013", "C208", "2026-12-01T08:45:00+05:30", "delivered", 0, 25, [("BRD-WW", 1), ("CRD-400", 1)])
    fx("O2014", "C202", "2026-12-01T07:00:00+05:30", "delivered", 0, 30, [("BTR-100", 2), ("CHP-50", 3)])
    fx("O2015", "C207", None, "cancelled", 0, 0, [("SHM-340", 1)])
    fx("O2016", "C208", None, "out_for_delivery", 0, 25, [("MLK-1L", 1), ("BAN-6", 1)])
    fx("O2017", "C209", "2026-11-29T09:00:00+05:30", "delivered", 37, 30, [("MLK-1L", 1), ("JAR-1L", 1)])

    refunds += [
        ("R0501", "O2008", 180.0, "2026-11-05T10:00:00+05:30"),
        ("R0502", "O2009", 240.0, "2026-11-15T10:00:00+05:30"),
        ("R0503", "O2010", 60.0, "2026-11-25T10:00:00+05:30"),
        ("R0504", "O2012", 155.0, "2026-11-28T11:30:00+05:30"),
        ("R0505", "O2015", 375.0, "2026-11-29T16:00:00+05:30"),
    ]
    return customers, orders, items, refunds


SCHEMA = """
CREATE TABLE customers(customer_id TEXT PRIMARY KEY, name TEXT NOT NULL, tier TEXT NOT NULL
    CHECK (tier IN ('gold','silver','standard')), tier_valid_until TEXT);
CREATE TABLE orders(order_id TEXT PRIMARY KEY, customer_id TEXT NOT NULL REFERENCES customers(customer_id),
    delivered_at TEXT, status TEXT NOT NULL, coupon_inr REAL NOT NULL DEFAULT 0, delivery_fee_inr REAL NOT NULL DEFAULT 0);
CREATE TABLE order_items(order_id TEXT NOT NULL REFERENCES orders(order_id), sku TEXT NOT NULL, name TEXT NOT NULL,
    perishable INTEGER NOT NULL CHECK (perishable IN (0,1)), qty INTEGER NOT NULL, unit_price_inr REAL NOT NULL);
CREATE TABLE refunds(refund_id TEXT PRIMARY KEY, order_id TEXT NOT NULL REFERENCES orders(order_id),
    amount_inr REAL NOT NULL, created_at TEXT NOT NULL);
CREATE INDEX idx_orders_customer ON orders(customer_id);
CREATE INDEX idx_items_order ON order_items(order_id);
CREATE INDEX idx_refunds_order ON refunds(order_id);
"""


KB = {
    "KB-001": ("Refund policy overview", """Saathi Mart refunds items that arrive damaged, missing or wrong.
- Perishable items (milk, eggs, paneer, curd, bread, fruits, vegetables, meat) can be refunded within 48 hours of delivery.
- Other (non-perishable) items can be refunded within 7 days of delivery.
- The time is counted from the delivery time shown on your order.
- If you used a coupon, the discount is shared across the items in proportion to their price, so the refund for an item is its price minus its share of the coupon.
- The delivery fee is refunded only when the whole order is refunded.
See KB-002, KB-003, KB-010 and KB-011 for details."""),
    "KB-002": ("Perishable items: 48-hour refund window", """Perishable items such as milk, dahi, paneer, eggs, bread, butter, fruits, vegetables and chicken must be reported within 48 hours of delivery.
After 48 hours we cannot refund a perishable item, because we cannot check how it was stored.
Please share a photo of the item and the order ID when you write to us."""),
    "KB-003": ("Non-perishable items: 7-day refund window", """Packaged and household items (rice, atta, dal, oil, detergents, toiletries, kitchenware) can be refunded within 7 days of delivery if they are damaged, missing or wrong.
Keep the item and the packaging until the refund is done; we may arrange a pickup (see KB-027)."""),
    "KB-004": ("Reporting a damaged item", """If an item arrived damaged (broken, leaking, crushed, spoiled):
1. Note your order ID (for example O1234).
2. Take a clear photo of the item.
3. Write to support with the order ID and the item name.
We check the refund window (48 hours for perishables, 7 days for others) and refund the item's price minus any coupon share."""),
    "KB-005": ("Missing items in your order", """If an item is missing from your delivery, tell us the order ID and which item is missing.
We check the packing record. Missing items are refunded within the same windows as damaged items (48 hours for perishables, 7 days for other items)."""),
    "KB-006": ("Wrong item delivered", """If you received a different product from the one you ordered, tell us the order ID, the item you ordered and what you received.
The ordered item is refunded (price minus coupon share) within the refund window. You may keep or return the wrong item; our rider can collect it (KB-027)."""),
    "KB-007": ("Late delivery", """We try to deliver within the slot you chose. Delays can happen because of traffic, rain or high demand.
A late delivery on its own does not make the order eligible for a refund. If items arrived damaged because of the delay, report them as damaged (KB-004).
If your order is still not delivered, you can track it in the app under My Orders."""),
    "KB-008": ("Refund status and timelines", """Once a refund is approved you can see it under My Orders > Refunds.
- Gold members with an active membership: instant refund to the Saathi wallet.
- Everyone else: refund to the original payment method in 5-7 working days (UPI and wallets are usually faster).
If a refund is not visible after 7 working days, share the order ID and refund ID with support."""),
    "KB-009": ("Gold membership benefits", """Gold members get free delivery on orders above Rs 199, early access to sales, and instant refunds to their Saathi wallet.
Benefits apply only while the membership is valid (check the 'valid until' date in your profile). After it expires, refunds go to the original payment method."""),
    "KB-010": ("Coupons and refunds", """When an order used a coupon, the coupon discount is split across all items in proportion to their price.
Example: an order of Rs 800 with a Rs 80 coupon. An item costing Rs 200 carries Rs 20 of the coupon, so its refund is Rs 180.
Coupons themselves are not given back as cash."""),
    "KB-011": ("Delivery fee refunds", """The delivery fee is refunded only when the whole order is refunded (every item in the order).
If only some items are refunded, the delivery fee is not refunded."""),
    "KB-012": ("High-value claims and escalations", """Some claims are reviewed by a senior support specialist before the refund is made:
- claims above Rs 5,000, and
- a customer's 4th refund within 30 days.
Escalated claims are usually reviewed within 24 hours. You will receive an update by SMS and email."""),
    "KB-013": ("Changing your delivery address", """You can change the delivery address before the order is packed: open My Orders, select the order and tap 'Change address'.
After packing starts the address cannot be changed; you can cancel the order instead (KB-014). Saved addresses can be edited under Profile > Addresses."""),
    "KB-014": ("Cancelling an order", """You can cancel an order from My Orders until it is out for delivery. Prepaid orders that are cancelled are refunded in full, including the delivery fee, to the original payment method (Gold members: wallet)."""),
    "KB-015": ("Payment methods", """We accept UPI, debit and credit cards, net banking, the Saathi wallet and cash on delivery (orders up to Rs 3,000).
We do not accept any other payment methods."""),
    "KB-016": ("Where we deliver", """Saathi Mart delivers across Pune and Pimpri-Chinchwad, including Kothrud, Baner, Hinjewadi, Wakad, Hadapsar, Viman Nagar, Kharadi and Aundh. Enter your pincode in the app to check delivery."""),
    "KB-017": ("Delivery slots", """Choose a 30-minute express slot or a 2-hour scheduled slot between 6 AM and 11 PM. Express slots depend on rider availability."""),
    "KB-018": ("Using your Saathi wallet", """Wallet balance can be used on any order. Refunds credited to the wallet do not expire. Wallet money cannot be moved to a bank account."""),
    "KB-019": ("Login and OTP problems", """If you do not receive the OTP, check your network, wait 60 seconds and tap 'Resend'. After 5 failed attempts the account is locked for 30 minutes."""),
    "KB-020": ("Refund kaise milega? (Hinglish)", """Agar aapka saaman damaged, missing ya galat aaya hai to refund milta hai.
- Perishable cheezein (doodh, dahi, paneer, ande, bread, phal, sabzi) ke liye delivery ke 48 ghante ke andar batayein.
- Baaki cheezon ke liye 7 din ka time hai.
- Coupon laga tha to discount har item mein uske price ke hisaab se baant diya jaata hai.
- Delivery fee tabhi wapas milti hai jab poora order refund ho."""),
    "KB-021": ("Saaman toota ya kharab aaya? (Hinglish)", """Agar item toota, leak ya kharab aaya hai, to order ID aur item ka naam bhejiye, saath mein photo bhi.
Perishable item 48 ghante ke andar aur baaki items 7 din ke andar report karne par refund milta hai."""),
    "KB-022": ("Order late hai? (Hinglish)", """Kabhi kabhi traffic, baarish ya zyada orders ki wajah se delivery late ho jaati hai. Sirf late hone par refund nahi milta.
App mein My Orders mein jaakar order track kar sakte hain. Agar late hone ki wajah se saaman kharab hua hai to use damaged item ki tarah report karein (KB-021)."""),
    "KB-023": ("Item nahi aaya? (Hinglish)", """Agar order mein koi item missing hai, to order ID aur missing item ka naam batayein. Missing item ka refund bhi wahi time limit mein milta hai: perishable ke liye 48 ghante, baaki ke liye 7 din."""),
    "KB-024": ("Gold membership aur instant refund (Hinglish)", """Gold members ko refund turant Saathi wallet mein milta hai, lekin sirf tab jab membership valid ho. Membership expire hone ke baad refund original payment method mein 5-7 working days mein aata hai."""),
    "KB-025": ("Freshness and product quality", """We check fruits, vegetables, dairy and meat for freshness before packing. If something is not fresh on arrival, report it as damaged within 48 hours (KB-004)."""),
    "KB-026": ("Substitutions", """If an item is out of stock, we may offer a similar item at the same or lower price. You can turn off substitutions under Settings. A substitution you did not accept can be reported as a wrong item (KB-006)."""),
    "KB-027": ("Return pickups", """For damaged or wrong non-perishable items we may schedule a free pickup within 48 hours. Keep the item in its original packaging. Perishable items are not picked up."""),
    "KB-028": ("Contacting support", """Support is available in English, Hindi and Marathi from 7 AM to 11 PM every day via in-app chat. Always include your order ID so we can help faster."""),
    "KB-029": ("Privacy and your data", """We use your phone number and address only to deliver orders and contact you about them. Support agents will never ask for your OTP, card number or UPI PIN."""),
    "KB-030": ("Invoices and GST", """A GST invoice is available for every delivered order under My Orders > Download invoice. Business customers can add a GSTIN in Profile before ordering."""),
    "KB-031": ("Galat item aaya? (Hinglish)", """Agar aapko order kiye hue item ki jagah koi doosra item mila hai, to order ID, order kiya hua item aur mila hua item batayein. Order kiye hue item ka refund (price minus coupon share) refund window ke andar milega."""),
    "KB-032": ("Repeated refunds", """To keep refunds fair, a customer's 4th refund within 30 days is reviewed by a specialist before it is paid (see KB-012). This is a routine check, not an accusation."""),
}


def main():
    ap = argparse.ArgumentParser()
    root = Path(__file__).resolve().parent.parent
    ap.add_argument("--db", default=str(root / "data" / "saathi.db"))
    ap.add_argument("--docs", default=str(root / "data" / "kb"))
    a = ap.parse_args()

    customers, orders, items, refunds = build_rows()
    db = Path(a.db)
    db.parent.mkdir(parents=True, exist_ok=True)
    if db.exists():
        db.unlink()
    con = sqlite3.connect(db)
    con.executescript(SCHEMA)
    con.executemany("INSERT INTO customers VALUES (?,?,?,?)", customers)
    con.executemany("INSERT INTO orders VALUES (?,?,?,?,?,?)", orders)
    con.executemany("INSERT INTO order_items VALUES (?,?,?,?,?,?)", items)
    con.executemany("INSERT INTO refunds VALUES (?,?,?,?)", refunds)
    con.commit()
    con.close()

    docs = Path(a.docs)
    docs.mkdir(parents=True, exist_ok=True)
    for old in docs.glob("KB-*.md"):
        old.unlink()
    for kid, (title, body) in KB.items():
        (docs / f"{kid}.md").write_text(f"# {title}\n\n{body}\n", encoding="utf-8")

    total = len(customers) + len(orders) + len(items) + len(refunds)
    print(f"customers={len(customers)} orders={len(orders)} order_items={len(items)} "
          f"refunds={len(refunds)} total_rows={total} kb_docs={len(KB)}")


if __name__ == "__main__":
    main()
