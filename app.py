import streamlit as st
import pandas as pd
from mlxtend.preprocessing import TransactionEncoder
from mlxtend.frequent_patterns import fpgrowth, association_rules
import kagglehub
import os

# Configure the Streamlit page
st.set_page_config(page_title="Product Recommender", layout="centered")

# This tells Streamlit to "memorize" the results so it only runs the math ONCE
@st.cache_data(show_spinner=False)
def load_and_mine_data():
    # 1. Automatically download the dataset from Kaggle
    dataset_path = kagglehub.dataset_download('heeraldedhia/groceries-dataset')

    # Read the downloaded file
    df = pd.read_csv(os.path.join(dataset_path, 'Groceries_dataset.csv'))

    # 2. Process transactions
    transactions_df = df.groupby('Member_number')['itemDescription'].apply(list).reset_index()
    transactions = transactions_df['itemDescription'].tolist()

    # 3. One-Hot Encoding
    te = TransactionEncoder()
    te_ary = te.fit(transactions).transform(transactions)
    df_encoded = pd.DataFrame(te_ary, columns=te.columns_)

    # 4. Run FP-Growth
    frequent_itemsets = fpgrowth(df_encoded, min_support=0.005, use_colnames=True)

    # 5. Generate Rules
    rules = association_rules(frequent_itemsets, metric="lift", min_threshold=1.0)

    # 6. Extract unique items for the dropdown
    unique_items = sorted(df['itemDescription'].unique())

    return rules, unique_items

# --- User Interface ---
st.title("🛒 Smart Product Recommender")
st.write("Select an item below to see what customers are most likely to buy next based on historical FP-Growth association rules.")

# The spinner will only show up the very first time the app is opened
with st.spinner("Mining transaction data using FP-Growth... (This will only take a moment)"):
    rules, unique_items = load_and_mine_data()

selected_item = st.selectbox("What is the customer buying?", unique_items)

if st.button("Get Recommendations"):
    relevant_rules = rules[rules['antecedents'].apply(lambda x: selected_item in x)].copy()

    if relevant_rules.empty:
        st.warning(f"No strong purchase patterns found for '{selected_item}'. Try a more common item like 'whole milk' or 'yogurt'.")
    else:
        relevant_rules = relevant_rules.sort_values('lift', ascending=False).head(5)
        st.success(f"Customers buying **{selected_item}** also frequently buy:")

        for index, row in relevant_rules.iterrows():
            consequents = ", ".join(list(row['consequents']))
            confidence = row['confidence'] * 100
            lift = row['lift']
            st.info(f"👉 **{consequents}** (Confidence: {confidence:.1f}%, Lift: {lift:.2f})")
