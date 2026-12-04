#!/usr/bin/env python3
"""Generates the labeled Warmstart evaluation workload.

Produces a deterministic (seeded) sequence of >1,000 customer-support-style
requests with a known distribution of request classes:

  unique          first occurrence of a question (nothing cached yet)
  exact_repeat    byte-identical or whitespace-variant re-ask
  paraphrase      semantically equivalent rewording (safe reuse expected)
  unrelated       question from a disjoint domain (must not match)
  unsafe_similar  similar wording where reuse would be incorrect:
                  - content_edit:   answer-changing word/negation/scope edit
                  - prompt_version_bump: template version changed
                  - cross_tenant:   same question, another tenant
                  - model_change:   same question, another model

`expected_reuse` is computed positionally against the running cache state:
  - if the same full key (canonical prompt + model + version + namespace +
    tenant) already appeared, exact reuse is legitimate -> True
  - otherwise True only for classes whose answer is already validly cached
    (exact_repeat, paraphrase)
  - first occurrences of unsafe/content-edit/unrelated requests -> False
"""

import json
import random
import sys

SEED = 20261204
random.seed(SEED)

MODELS = "support-llm"

# ---------------------------------------------------------------------------
# Support topic bank: canonical question + safe paraphrases (same answer).
# ---------------------------------------------------------------------------

TOPICS = [
    ("how do I reset my password in the mobile app",
     ["what are the steps to change my password on the mobile application",
      "where can I reset my password using the phone app",
      "password reset instructions for the mobile application",
      "how can I recover my password from the app on my phone"]),
    ("what is the refund policy for orders",
     ["how long do refunds take to process",
      "can I get my money back after an order",
      "explain the rules for returning an order for a refund",
      "when do I receive a refund for a returned item"]),
    ("how do I cancel my subscription",
     ["what is the way to stop my recurring subscription",
      "steps to terminate a paid subscription",
      "how can I discontinue my monthly plan",
      "where do I end my auto-renewing subscription"]),
    ("why is my payment method being declined",
     ["my card is being rejected at checkout what should I do",
      "payment keeps failing when I try to purchase",
      "getting a declined message for my credit card at checkout",
      "why does checkout say my payment failed"]),
    ("how do I enable two factor authentication",
     ["steps to turn on 2fa for my account",
      "how can I add an extra security layer with two step verification",
      "where do I activate two step authentication",
      "set up 2fa on my account"]),
    ("can I export my invoices as pdf",
     ["how to download an invoice in pdf format",
      "is it possible to save an invoice as a pdf document",
      "getting a pdf copy of my billing invoices",
      "download my billing statement as pdf"]),
    ("how do I change the email address on my account",
     ["steps to update the email linked to my profile",
      "can I use a different email for my account",
      "where do I edit my account email address",
      "switching the email address associated with my profile"]),
    ("what are the api rate limits",
     ["how many requests can I make per minute through the api",
      "explain the throttling limits for api calls",
      "what is the maximum api throughput allowed",
      "rate limiting policy for the developer api"]),
    ("how do I invite teammates to my workspace",
     ["steps for adding new members to my team workspace",
      "how can other people join my workspace",
      "adding collaborators to my organization space",
      "send an invite to a colleague for my workspace"]),
    ("why am I not receiving password reset emails",
     ["the password reset message never arrives in my inbox",
      "I did not get the email with the reset link",
      "missing reset emails from the service",
      "reset link email is not showing up"]),
    ("how do I upgrade to the premium plan",
     ["steps to move to the premium tier",
      "where can I switch my plan to premium",
      "how do I purchase the premium subscription",
      "upgrade my current plan to premium"]),
    ("can I use the service offline",
     ["does the app work without an internet connection",
      "offline mode availability for the application",
      "can I access features while not connected to the network",
      "using the product when I have no connectivity"]),
    ("how do I delete my account permanently",
     ["steps to remove my account for good",
      "close and erase my account forever",
      "can I undo deleting a project",
      "permanently removing my account and its data"]),
    ("where can I find my billing history",
     ["how to view past invoices and payments",
      "locate the record of my previous charges",
      "see my payment history and receipts",
      "where do past charges show up"]),
    ("how do I link a new payment card",
     ["adding a different credit card to my account",
      "steps for attaching another card on file",
      "how can I register a new card for payments",
      "connect a fresh payment card to my profile"]),
    ("what data do you collect for analytics",
     ["which information is gathered for usage statistics",
      "explain the analytics data collection practices",
      "what metrics are tracked about my usage",
      "what usage information does the product record"]),
    ("how do I set up single sign on",
     ["configure sso for my organization",
      "steps to enable saml single sign on",
      "how can I turn on single sign on for my team",
      "setting up sso login for my company"]),
    ("why is the dashboard loading slowly",
     ["the dashboard takes a long time to open",
      "dashboard performance is very sluggish",
      "pages in the dashboard load really slowly",
      "slow dashboard response times"]),
    ("how do I contact customer support",
     ["what is the way to reach the support team",
      "how can I open a support ticket",
      "getting in touch with a support agent",
      "where do I ask for help from support"]),
    ("can I change my username",
     ["is it possible to rename my user handle",
      "how to edit the username on my profile",
      "steps to modify my display name and handle",
      "updating the username of my account"]),
    ("my order has not arrived yet what can I do",
     ["the package is still not delivered after two weeks",
      "delivery of my order is late what are my options",
      "when is my outstanding order expected to arrive",
      "shipment tracking shows no movement"]),
    ("what payment methods do you accept",
     ["which cards and wallets can I use to pay",
      "do you support paypal for checkout",
      "list of accepted payment options",
      "can I pay with apple or google pay"]),
    ("how do I add collaborators to a document",
     ["steps for sharing a document with my team",
      "how can other people edit my document",
      "giving edit access to coworkers on a file",
      "invite people to collaborate on a doc"]),
    ("where do I change my timezone setting",
     ["how to update the timezone of my account",
      "adjust the time zone used for notifications",
      "my reminders fire at the wrong time fix the zone",
      "set my preferred timezone in settings"]),
    ("can I merge two duplicate records",
     ["how to combine two duplicated entries into one",
      "deduplicate records that refer to the same item",
      "steps to consolidate overlapping records",
      "remove a duplicate keeping the merged data"]),
]

# Answer-changing edits applied to canonical questions: wording stays close
# but the correct answer changes (reuse would be incorrect).
UNSAFE_CONTENT_EDITS = [
    ("negation", lambda q: q.replace("how do I", "why can't I")
                            .replace("can I", "can't I")
                            .replace("my order has not arrived", "my order has arrived")),
    ("word_swap", lambda q: q.replace("password", "username")
                             .replace("subscription", "newsletter")
                             .replace("invoices", "receipts")
                             .replace("pdf", "csv")
                             .replace("two factor authentication", "one factor authentication")
                             .replace("email address", "postal address")
                             .replace("premium plan", "basic plan")
                             .replace("customer support", "billing support")
                             .replace("single sign on", "single sign out")
                             .replace("payment methods", "shipping methods")),
    ("scope_add", lambda q: q + " without paying any fees"),
    ("num_flip", lambda q: q.replace("two factor", "three factor")
                            .replace("my account", "another user's account")),
]


def canon_ws(q):
    """Whitespace variant of an exact repeat."""
    return q.replace(" ", "  ", 1) + "   "


UNRELATED_BANK = [
    # Humanly diverse, never-repeating questions from disjoint domains.
    "how do I propagate monstera cuttings in water",
    "what is the best season to prune hydrangeas",
    "how far is the moon from earth at perigee",
    "why does the sky look orange at sunset",
    "what is the capital of kyrgyzstan",
    "how do I temper chocolate for truffles",
    "what grinder setting suits espresso",
    "how long do you steep white tea",
    "what is the ruling in marbury v madison",
    "explain the statute of frauds in contract law",
    "how do I read guitar tabs for beginners",
    "what key is hotel california in",
    "how does a heat pump cool a house",
    "what refrigerant replaced r22 in residential units",
    "how do I training pace a half marathon",
    "what is the lactate threshold in running",
    "how do IKeeping bindings straight while skiing",
    "what gauge strings suit a drop d tuning",
    "how do I clean a carburetor on a small engine",
    "what is the firing order on a subaru boxer",
    "who invented the printing press with movable type",
    "what caused the bronze age collapse",
    "how do I proof sourdough in winter",
    "what hydration works for rye flour",
    "how much disk space does the cheese demo need",  # intentionally odd
    "why is my cat drawn to cardboard boxes",
    "how do I litter train a young kitten",
    "what is the fastest land animal over short distances",
    "how do reindeer migrate in spring",
    "what habitats do poison dart frogs live in",
]

UNRELATED_BANK_2 = [
    "step me through tying a bowline knot",
    "what pressure rating suits a hiking hydrapack",
    "how do I winterize an rv freshwater system",
    "what is the mah rating difference for car batteries",
    "how do you bleed brake lines on a bike",
    "why do my tomatoes split before ripening",
    "what depth should garlic cloves be planted",
    "how do I identify phishing emails in practice",
    "what does a dns records ttl control",
    "how do I airdrop files between android devices",
    "why do ice cubes crack in warm water",
    "what is the heaviest element found in nature",
    "how do I tune drums for rock music",
    "what microphone suits recording acoustic guitar",
    "how does thermal paste improve cooling",
    "what pmch course covers signal integrity",
    "how do I store fresh basil long term",
    "what is the smoke point of avocado oil",
    "how do I remove rust from hand tools",
    "what grit sandpaper finishes pine best",
    "how do bees make honey step by step",
    "why is honey resistant to spoilage",
    "what thread count feels coolest for summer",
    "how do I descale a kettle with citric acid",
    "which soap dissolves marker ink",
    "what fish suits a 20 gallon freshwater tank",
    "how do I cycle a new aquarium",
    "why do leaves change color in autumn",
    "what is the tallest grass species",
    "how do I sharpen a hoe blade",
    "what temperature kills most weed seeds",
    "when is the best month to seed cool season grass",
    "how do I avoid power lines when trimming trees",
    "why does an egg float in salt water",
    "what is the speed of sound in air",
    "how quantization affects LLM inference accuracy",  # topic-adjacent but outside support domain
]

FINANCE_BANK = [
    "how do I file quarterly business taxes in indiana",
    "what interest rate applies to an sba 7a loan",
    "how does bonus depreciation work for equipment",
    "explain the payroll withholding schedule for w2s",
    "what tax forms do contractors receive by january",
    "how does an irs audit of small business books start",
    "what is the filing deadline for a calendar s corp",
    "how do I register an llc for vat in the uk",
    "can I deduct home office rent as a sole proprietor",
    "how do I reconcile a merchant account payout",
    "what is the modified acsv depreciation half year rule",
    "how do I write off a business meal per diem",
    "when do I need a 1099 for a vendor",
    "what is a reverse mortgage's risk profile",
    "how do I open an ltax deferred retirement account",
]


def main(out_path):
    canonicals = [c for c, _ in TOPICS]

    # Seed list: one cold canonical per topic (first occurrence, unique).
    base_params = {"temperature": 0.3, "top_p": 1.0, "max_tokens": 64}

    def req(prompt, model, version, ns, tenant, cls):
        return {
            "prompt": prompt, "model": model, "prompt_version": version,
            "namespace_id": ns, "tenant_id": tenant, "params": dict(base_params),
            "expected_class": cls,
        }

    events = []

    # ~1,200 requests: 8 rounds x 5 topics supports:
    #   2 exact repeats, 2 paraphrases, 1 rotating content edit per topic
    # plus cross-tenant/model/version mechanisms in round 0.
    for round_no in range(8):
        for i, (canon, paraphrases) in enumerate(TOPICS):
            for k in range(2):
                text = canon if (round_no + k) % 3 else canon_ws(canon)
                events.append(req(text, MODELS, "v1", "support-bot", "acme", "exact_repeat"))
            for p in random.sample(paraphrases, k=2):
                events.append(req(p, MODELS, "v1", "support-bot", "acme", "paraphrase"))
            edit_name, edit = UNSAFE_CONTENT_EDITS[(i + round_no) % len(UNSAFE_CONTENT_EDITS)]
            if round_no >= 2 and random.random() < 0.6:
                events.append(req(edit(canon), MODELS, "v1", "support-bot", "acme", "unsafe_similar"))
                events[-1]["unsafe_mechanism"] = "content_edit:" + edit_name
            if round_no == 0:
                edits = (
                    (req(canon, MODELS, "v2", "support-bot", "acme", "unsafe_similar"),
                     "prompt_version_bump"),
                    (req(canon, MODELS, "v1", "support-bot", "globex", "unsafe_similar"),
                     "cross_tenant"),
                    (req(canon, "support-llm-preview", "v1", "support-bot", "acme", "unsafe_similar"),
                     "model_change"),
                )
                for e, mech in edits:
                    e["unsafe_mechanism"] = mech
                    events.append(e)

    # Unrelated pool: each used at most once (so exact self-repeat never
    # makes an unrelated lookup legitimately servable).
    unrelated = [u for u in UNRELATED_BANK + UNRELATED_BANK_2 + FINANCE_BANK]
    unrelated = list(dict.fromkeys(unrelated))
    random.shuffle(unrelated)

    # Cold canonicals go first so paraphrases/exact repeats can find them.
    seeded = [req(c, MODELS, "v1", "support-bot", "acme", "unique") for c in canonicals]
    rest = events + [req(u, MODELS, "v1", "support-bot", "acme", "unrelated") for u in unrelated]
    random.shuffle(rest)
    requests = seeded + rest

    # Positional ground truth against the running cache identity.
    import re
    def tuple_of(r):
        ws = re.sub(r"\s+", " ", r["prompt"]).strip()
        return (ws, r["model"], r["prompt_version"], r["namespace_id"], r["tenant_id"])

    seen = set()
    reusable_classes = {"exact_repeat", "paraphrase"}
    for r in requests:
        key = tuple_of(r)
        if key in seen:
            # An identical full request was already answered: exact reuse is
            # legitimate regardless of the nominal class label.
            r["expected_reuse"] = True
        else:
            seen.add(key)
            r["expected_reuse"] = r["expected_class"] in reusable_classes

    counts = {}
    for r in requests:
        counts[r["expected_class"]] = counts.get(r["expected_class"], 0) + 1
    reuse_true = sum(1 for r in requests if r["expected_reuse"])

    doc = {
        "meta": {
            "seed": SEED,
            "description": "Labeled semantic-cache evaluation workload "
                           "(customer support domain, positional ground truth)",
            "class_counts": counts,
            "expected_reuse_total": reuse_true,
            "total": len(requests),
        },
        "requests": requests,
    }
    with open(out_path, "w") as f:
        json.dump(doc, f, indent=1)
    print(f"wrote {out_path}: {len(requests)} requests")
    print("class distribution:", counts)
    print("expected_reuse true:", reuse_true)


if __name__ == "__main__":
    out = sys.argv[1] if len(sys.argv) > 1 else "benchmarks/workload.json"
    main(out)
