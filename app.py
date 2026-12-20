import os
import pandas as pd
import streamlit as st
from optimizer import load_data, optimize_basket

st.set_page_config(page_title="SmartCart AI", page_icon="🛒", layout="wide")

st.title("🛒 SmartCart AI — Delivery-Aware Grocery Basket Optimizer")
st.caption("Compares unit prices and checkout totals across Blinkit, BigBasket, and Zepto.")

# Load the 30-item starter dataset
df = load_data("groceries_30.csv")
all_items = sorted(df["item_group"].unique().tolist())

# --- Sidebar Controls ---
st.sidebar.header("1. Build Your Basket")
selected_items = st.sidebar.multiselect(
    "Choose grocery items:",
    options=all_items,
    default=all_items[:6],
)

budget = st.sidebar.slider("Your Budget (₹)", min_value=100, max_value=1500, value=700, step=50)

st.sidebar.header("2. Delivery Fee Rules")
delivery_fee = st.sidebar.number_input("Delivery Fee per App (₹)", min_value=0, max_value=100, value=25)
free_delivery_min = st.sidebar.number_input("Free Delivery Above (₹)", min_value=0, max_value=2000, value=500)
handling_fee = st.sidebar.number_input("Handling Fee per App (₹)", min_value=0, max_value=50, value=5)

if not selected_items:
    st.warning("Select at least one item in the left sidebar to run the optimizer.")
    st.stop()

# Run the optimizer
results = optimize_basket(
    df,
    selected_items=selected_items,
    delivery_fee=float(delivery_fee),
    free_delivery_min=float(free_delivery_min),
    handling_fee=float(handling_fee),
)

best = results["smart_optimal"]
naive = results["naive_split"]
singles = results["single_stores"]
worst_single_total = max(r["grand_total"] for r in singles.values())
savings_vs_worst = round(worst_single_total - best["grand_total"], 2)

# --- Top Metrics Row ---
col1, col2, col3, col4 = st.columns(4)
col1.metric("Best Strategy", " + ".join(best["platforms_used"]))
col2.metric("Final Checkout Total", f"₹{best['grand_total']:.2f}", f"Fees: ₹{best['total_fees']:.2f}")
col3.metric("You Save (vs. Costliest App)", f"₹{savings_vs_worst:.2f}")
budget_diff = round(budget - best["grand_total"], 2)
col4.metric(
    "Budget Status",
    "Within Budget ✅" if budget_diff >= 0 else "Over Budget ⚠️",
    f"₹{abs(budget_diff):.2f} {'left' if budget_diff >= 0 else 'over'}",
)

# --- Strategy Comparison Chart ---
st.subheader("📊 Strategy Comparison (Items + Delivery & Handling Fees)")
comparison_rows = []
for plat, res in singles.items():
    comparison_rows.append({
        "Strategy": f"{plat} Only",
        "Items (₹)": res["items_subtotal"],
        "Fees (₹)": res["total_fees"],
        "Grand Total (₹)": res["grand_total"],
    })
comparison_rows.append({
    "Strategy": "Naive Split (Cheapest Item)",
    "Items (₹)": naive["items_subtotal"],
    "Fees (₹)": naive["total_fees"],
    "Grand Total (₹)": naive["grand_total"],
})
comparison_rows.append({
    "Strategy": "SmartCart Optimal",
    "Items (₹)": best["items_subtotal"],
    "Fees (₹)": best["total_fees"],
    "Grand Total (₹)": best["grand_total"],
})

comp_df = pd.DataFrame(comparison_rows)
c1, c2 = st.columns([1.2, 1])
with c1:
    st.dataframe(comp_df, use_container_width=True, hide_index=True)
with c2:
    st.bar_chart(comp_df.set_index("Strategy")["Grand Total (₹)"])

# --- Winning Basket Breakdown ---
st.subheader("🧾 Recommended Shopping Cart")
display_cols = [
    "item_group", "brand", "product_name", "platform",
    "price", "mrp", "price_per_100_unit", "unit_label"
]
st.dataframe(best["cart_df"][display_cols], use_container_width=True, hide_index=True)

# --- Optional Grounded Gemini AI Summary ---
st.subheader("🤖 AI Shopping Advisor")
if st.button("Explain This Recommendation with Gemini"):
    api_key = os.environ.get("GEMINI_API_KEY")
    if not api_key:
        st.info("Set $env:GEMINI_API_KEY in PowerShell first to enable the Gemini explanation.")
    else:
        from google import genai
        client = genai.Client(api_key=api_key)
        prompt = (
            "You are a helpful grocery shopping assistant. Using ONLY the numbers below, "
            "write 3 short bullet points explaining why the SmartCart Optimal basket won, "
            "how delivery fees affected splitting across apps, and whether the user is within budget.\n\n"
            f"User Budget: ₹{budget}\n"
            f"Comparison Table:\n{comp_df.to_string(index=False)}\n"
            f"Winning Platforms: {', '.join(best['platforms_used'])}\n"
        )
        with st.spinner("Asking Gemini..."):
            response = client.models.generate_content(
                model="gemini-3.5-flash-lite",
                contents=prompt,
            )
            st.markdown(response.text)