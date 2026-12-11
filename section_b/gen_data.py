"""Generate synthetic English/Hinglish order-complaint extraction data.

Labels are fixed first (intent, sentiment, which fields appear), then the
message is assembled from slot-filled template pieces, so every label is
grounded in the text by construction. A field that is null is never mentioned.

Usage: python gen_data.py --out data --train 1500 --val 200 --test 200
"""
import argparse, json, random, re

INTENTS = ["late_delivery", "missing_item", "damaged_item", "wrong_item",
           "refund_status", "payment_issue", "cancel_order", "other"]

PRODUCTS = ["Amul Taaza milk 1L", "Aashirvaad atta 5kg", "Fortune sunflower oil 1L", "Tata salt 1kg",
            "Maggi noodles pack", "Britannia bread", "Mother Dairy paneer 200g", "basmati rice 5kg",
            "toor dal 1kg", "Surf Excel 2kg", "Dettol handwash", "Colgate toothpaste",
            "Nescafe Classic 100g", "Red Label tea 500g", "banana 1 dozen", "Alphonso mango box",
            "tomato 1kg", "onion 2kg", "eggs 30 pack", "chicken curry cut 500g", "Haldiram bhujia",
            "Kissan jam", "Parle-G family pack", "Bisleri 20L can", "Harpic toilet cleaner",
            "Vim dishwash gel", "Amul butter 500g", "curd 400g", "Dabur honey 500g", "Lays chips combo",
            "Pampers diapers M", "iPhone charger", "Philips LED bulb", "Prestige pressure cooker 3L",
            "Milton water bottle", "Saffola oats 1kg", "Real orange juice 1L", "Kellogg's cornflakes",
            "Lizol floor cleaner", "Godrej No.1 soap pack", "frozen peas 500g", "cold drink 2L bottle",
            "Bournvita 1kg", "dry fruits gift box", "coconut oil 500ml", "green chilli 250g",
            "ghee 1L", "watermelon", "atta noodles", "Dove shampoo 340ml"]

CITIES = ["Pune", "Mumbai", "Delhi", "Bengaluru", "Hyderabad", "Chennai", "Kolkata", "Ahmedabad",
          "Jaipur", "Lucknow", "Indore", "Nagpur", "Vadodara", "Surat", "Bhopal", "Noida",
          "Gurugram", "Chandigarh", "Patna", "Kochi", "Nashik", "Thane", "Varanasi", "Kanpur", "Coimbatore"]


def order_id(r):
    n = r.randint(10000, 9999999)
    fmt = r.choice(["ORD{n}", "ORD-{n}", "#{n}", "OD{n}", "SM-{n}", "{n}"])
    return fmt.format(n=n)  # label drops a leading '#', see make_row


def amount(r):
    return r.choice([r.randint(49, 999), r.randint(100, 4999), r.randrange(100, 20000, 10)])


def money(r, a):
    return r.choice([f"Rs {a}", f"Rs. {a}", f"₹{a}", f"{a} rupees", f"INR {a}", f"₹ {a}"])


# Intent core sentences. {P} product phrase or a generic noun when no product.
CORE = {
 "late_delivery": {
  "en": ["The delivery was promised in 30 minutes but it has been over 3 hours and {P} still has not arrived.",
         "My order with {P} was supposed to reach yesterday evening and it is still not delivered.",
         "The app keeps showing 'arriving soon' for {P} since morning but nobody has come.",
         "Delivery of {P} is late by two days now and the tracking is not updating at all."],
  "hi": ["Delivery 30 min mein promise kiya tha but 3 ghante ho gaye, {P} abhi tak nahi aaya.",
         "{P} kal shaam tak aana tha, aaj bhi deliver nahi hua hai.",
         "App pe subah se 'arriving soon' dikh raha hai {P} ke liye, koi aaya hi nahi.",
         "{P} ki delivery do din late ho chuki hai aur tracking bhi update nahi ho rahi."]},
 "missing_item": {
  "en": ["The bag came today but {P} was missing from it even though the bill shows it.",
         "I received the order but {P} was not inside the packet.",
         "Everything else arrived except {P}, which I was charged for."],
  "hi": ["Bag aaj aaya but usme {P} tha hi nahi, bill mein dikh raha hai.",
         "Order mila par packet ke andar {P} nahi tha.",
         "Baaki sab aa gaya bas {P} missing hai, paise toh kat gaye."]},
 "damaged_item": {
  "en": ["{P} arrived completely damaged, the packet was torn and leaking.",
         "When I opened the box, {P} was broken and unusable.",
         "{P} reached in a crushed condition and it had gone bad."],
  "hi": ["{P} bilkul damaged aaya, packet phata hua tha aur leak ho raha tha.",
         "Box khola toh {P} toota hua tha, use nahi kar sakte.",
         "{P} pichka hua aaya aur kharab ho chuka tha."]},
 "wrong_item": {
  "en": ["I ordered {P} but received something completely different.",
         "Instead of {P}, the delivery person handed me a different brand and size.",
         "The packet had a wrong product, I had ordered {P}."],
  "hi": ["Maine {P} order kiya tha par kuch aur hi bhej diya.",
         "{P} ki jagah delivery wale ne dusra brand aur size de diya.",
         "Packet mein galat product aaya, maine toh {P} manga tha."]},
 "refund_status": {
  "en": ["I returned {P} last week and was told the refund would come in 3 days, but I have not got it yet. Can you share the status?",
         "Could you tell me the current status of my refund for {P}?",
         "The refund for {P} shows 'initiated' for 6 days, when will it be credited?"],
  "hi": ["Pichle hafte {P} return kiya tha, bola tha 3 din mein refund aayega, abhi tak nahi aaya. Status batao?",
         "{P} ke refund ka kya status hai abhi?",
         "{P} ka refund 6 din se 'initiated' dikha raha hai, kab credit hoga?"]},
 "payment_issue": {
  "en": ["The payment for {P} failed on the app but the money was debited from my account.",
         "I was charged twice while paying for {P}.",
         "My UPI payment for {P} is stuck in pending and the order did not go through."],
  "hi": ["{P} ka payment app pe fail dikhaya but account se paise kat gaye.",
         "{P} ke liye payment karte waqt do baar paise kat gaye.",
         "{P} ka UPI payment pending mein atka hai aur order place nahi hua."]},
 "cancel_order": {
  "en": ["Please cancel my order for {P}, I do not need it anymore.",
         "I placed the order for {P} by mistake, kindly cancel it before dispatch.",
         "I want to cancel {P} as I found it elsewhere."],
  "hi": ["Please mera {P} wala order cancel kar do, ab nahi chahiye.",
         "{P} galti se order ho gaya, dispatch se pehle cancel kar dijiye.",
         "{P} cancel karna hai, mujhe kahin aur mil gaya."]},
 "other": {
  "en": ["I wanted to ask if you deliver {P} on Sundays as well.",
         "Can I change the delivery address for {P} to my office?",
         "Is there any membership offer that applies to {P}?"],
  "hi": ["Ye puchna tha ki kya {P} Sunday ko bhi deliver karte ho?",
         "{P} ka delivery address office ka kar sakte hain kya?",
         "{P} pe koi membership offer lagta hai kya?"]},
}
GENERIC_P = {"en": ["my items", "the groceries", "the stuff I ordered", "my order"],
             "hi": ["mera saamaan", "groceries", "jo order kiya tha", "mera order"]}

ORDER_S = {"en": ["My order ID is {O}.", "Order number {O}.", "This is about order {O}.", "Reference: order {O}."],
           "hi": ["Order ID {O} hai.", "Mera order number {O} hai.", "Ye order {O} ke baare mein hai.", "Order {O} check karo."]}
CITY_S = {"en": ["I am in {C}.", "Delivery address is in {C}.", "I live in {C}.", "This is from {C}."],
          "hi": ["Main {C} se hoon.", "Address {C} ka hai.", "Main {C} mein rehta hoon.", "{C} se likh raha hoon."]}
AMT_S = {
 "late_delivery": {"en": ["I paid {A} for it.", "The bill was {A}."], "hi": ["{A} pay kiye the.", "Bill {A} ka tha."]},
 "missing_item": {"en": ["That item cost {A}.", "I was charged {A} for it."], "hi": ["Uska {A} laga tha.", "Uske {A} kate."]},
 "damaged_item": {"en": ["I want my {A} back.", "It cost {A}."], "hi": ["Mujhe {A} wapas chahiye.", "{A} ka tha."]},
 "wrong_item": {"en": ["I paid {A} for the right one.", "The amount was {A}."], "hi": ["Sahi wale ke {A} diye the.", "Amount {A} tha."]},
 "refund_status": {"en": ["The refund amount is {A}.", "I am waiting for {A}."], "hi": ["Refund {A} ka hai.", "{A} ka wait kar raha hoon."]},
 "payment_issue": {"en": ["{A} was deducted.", "The debited amount is {A}."], "hi": ["{A} deduct hue.", "{A} kat gaye."]},
 "cancel_order": {"en": ["Please refund the {A} I paid.", "I paid {A} online."], "hi": ["Jo {A} diye wo wapas karo.", "{A} online pay kiye the."]},
 "other": {"en": ["My cart total is {A}.", "My budget is around {A}."], "hi": ["Cart total {A} hai.", "Budget {A} ke aaspaas hai."]},
}
GREET = {"en": ["Hi,", "Hello team,", "Dear support,", "Hey,", ""], "hi": ["Hi,", "Hello,", "Namaste,", "Bhai,", ""]}
SENT_END = {
 "negative": {"en": ["This is really frustrating and very poor service.", "I am very disappointed, this keeps happening.",
                     "Totally unacceptable, please fix this today.", "Worst experience, I am angry."],
              "hi": ["Bahut bekaar service hai yaar, gussa aa raha hai.", "Har baar yahi hota hai, bilkul disappointed hoon.",
                     "Ye bilkul acceptable nahi hai, aaj hi solve karo.", "Bahut ghatiya experience hai."]},
 "neutral": {"en": ["Please let me know.", "Kindly check and update me.", "Waiting for your reply.", "Please look into it."],
             "hi": ["Please batao.", "Check karke update kar dena.", "Reply ka wait kar raha hoon.", "Dekh lijiye please."]},
 "positive": {"en": ["You usually do a great job, so thanks in advance!", "Love your app otherwise, thank you so much!",
                     "Your support has always been helpful, thanks a lot!", "Really happy with the service in general, cheers!"],
              "hi": ["Aap log usually mast kaam karte ho, thanks!", "Waise app bahut accha hai, thank you so much!",
                     "Support hamesha helpful raha hai, dhanyavaad!", "Service generally bahut badhiya hai, thanks!"]},
}
FILLER = {"en": ["I have been ordering from you for a long time.", "I checked the app twice before writing.",
                 "My family was waiting for this.", "I tried calling but could not get through.",
                 "Please treat this as a priority.", "I hope this gets sorted soon.",
                 "I already shared photos in the chat earlier."],
          "hi": ["Main kaafi time se aapse order karta hoon.", "Likhne se pehle app do baar check kiya.",
                 "Ghar pe sab wait kar rahe the.", "Call kiya par lag nahi raha.",
                 "Isko jaldi dekh lo please.", "Umeed hai jaldi solve hoga.",
                 "Photos chat mein pehle hi bhej diye the."]}
EXTRA = {"en": ["The last two orders were fine, so I was surprised.", "I am writing this from my office.",
                "My neighbour also had a similar issue last month.", "I will keep the packaging till you check.",
                "I generally order every weekend for the whole family.", "Your chat bot did not understand my problem.",
                "Please do not close the ticket without solving it.", "I have attached the invoice in the app."],
         "hi": ["Pichle do order theek the isliye surprise hua.", "Office se likh raha hoon abhi.",
                "Padosi ke saath bhi last month aisa hua tha.", "Packaging sambhal ke rakha hai jab tak aap check karo.",
                "Har weekend poori family ke liye order karta hoon.", "Chat bot ko problem samajh nahi aayi.",
                "Bina solve kiye ticket close mat karna please.", "Invoice app mein attach kar diya hai."]}
# intent -> allowed sentiments with weights
SENT_W = {"refund_status": [("neutral", .5), ("negative", .4), ("positive", .1)],
          "other": [("neutral", .55), ("positive", .35), ("negative", .1)],
          "cancel_order": [("neutral", .6), ("negative", .25), ("positive", .15)]}
DEFAULT_SW = [("negative", .7), ("neutral", .2), ("positive", .1)]


def wc(s):
    return len(s.split())


def make_row(r, idx, split):
    lang = "hi" if r.random() < 0.4 else "en"
    intent = r.choice(INTENTS)
    sents, ws = zip(*SENT_W.get(intent, DEFAULT_SW))
    sentiment = r.choices(sents, ws)[0]
    out = {"intent": intent, "sentiment": sentiment,
           "order_id": order_id(r) if r.random() < 0.75 else None,
           "product_name": r.choice(PRODUCTS) if r.random() < 0.75 else None,
           "city": r.choice(CITIES) if r.random() < 0.6 else None,
           "amount_inr": amount(r) if r.random() < 0.55 else None}
    P = out["product_name"] or r.choice(GENERIC_P[lang])
    core = r.choice(CORE[intent][lang]).replace("{P}", P)
    parts = [r.choice(GREET[lang])]
    mid = [core]
    if out["order_id"]:
        mid.append(r.choice(ORDER_S[lang]).replace("{O}", out["order_id"]))
        out["order_id"] = out["order_id"].lstrip("#")
    if out["city"]:
        mid.append(r.choice(CITY_S[lang]).replace("{C}", out["city"]))
    if out["amount_inr"] is not None:
        mid.append(r.choice(AMT_S[intent][lang]).replace("{A}", money(r, out["amount_inr"])))
    first = mid[0]; rest = mid[1:]; r.shuffle(rest)
    if r.random() < 0.3 and rest:  # sometimes put the order id / city before the complaint
        parts += rest + [first]
    else:
        parts += [first] + rest
    fillers = r.sample(FILLER[lang], len(FILLER[lang]))
    end = r.choice(SENT_END[sentiment][lang])
    text = " ".join(p for p in parts if p)
    target = r.choice([30, 35, 45, 60, 80, 100, 115])
    while wc(text + " " + end) < target and fillers:
        nxt = fillers.pop()
        if wc(text + " " + nxt + " " + end) > 120:
            break
        text += " " + nxt
        if not fillers and wc(text + " " + end) < target:  # long messages repeat with a second round of context
            fillers = r.sample(EXTRA[lang], len(EXTRA[lang]))
    text = re.sub(r"\s+", " ", text + " " + end).strip()
    return {"id": f"{split}-{idx:05d}", "input": text, "output": out}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default="data")
    ap.add_argument("--train", type=int, default=1500)
    ap.add_argument("--val", type=int, default=200)
    ap.add_argument("--test", type=int, default=200)
    ap.add_argument("--seed", type=int, default=7)
    a = ap.parse_args()
    seen = set()
    for split, n, seed in [("train", a.train, a.seed), ("val", a.val, a.seed + 1), ("test", a.test, a.seed + 2)]:
        r = random.Random(seed); rows = []
        while len(rows) < n:
            row = make_row(r, len(rows), split)
            if row["input"] in seen or not (30 <= wc(row["input"]) <= 120):
                continue
            seen.add(row["input"]); rows.append(row)
        with open(f"{a.out}/{split}.jsonl", "w", encoding="utf-8") as f:
            for row in rows:
                f.write(json.dumps(row, ensure_ascii=False) + "\n")
        print(split, len(rows))


if __name__ == "__main__":
    main()
