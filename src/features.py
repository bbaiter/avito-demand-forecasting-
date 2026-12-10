# src/features.py
import re
import numpy as np
import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.decomposition import TruncatedSVD
import fasttext
from pathlib import Path
from tempfile import TemporaryDirectory
from history import prior_day_statistics
from tqdm import tqdm

CATEGORICAL_COLS = [
    "region", "city", "parent_category_name", "category_name",
    "param_1", "param_2", "param_3", "user_type", "image_top_1",
]
TEXT_SVD_COMPONENTS = 100
TFIDF_MAX_FEATURES = 30000

def _clean_text(text: str) -> str:
    text = str(text).lower()
    text = re.sub(r"[^a-zа-яё0-9\s]", " ", text)
    return re.sub(r"\s+", " ", text).strip()

def _combine_text(df: pd.DataFrame) -> pd.Series:
    return (df["title"].fillna("") + " " + df["description"].fillna("")).apply(_clean_text)

class AvitoFeatureBuilder:
    def __init__(self):
        self.tfidf_word = TfidfVectorizer(dtype=np.float32, max_features=TFIDF_MAX_FEATURES, ngram_range=(1, 2), min_df=3, max_df=0.95)
        self.tfidf_char = TfidfVectorizer(dtype=np.float32, max_features=TFIDF_MAX_FEATURES, analyzer="char", ngram_range=(3, 5), min_df=3, max_df=0.95)
        self.svd_word = TruncatedSVD(n_components=TEXT_SVD_COMPONENTS, random_state=42)
        self.svd_char = TruncatedSVD(n_components=TEXT_SVD_COMPONENTS, random_state=42)
        self.w2v_model = None
        
        self.median_price_cat = None
        self.median_price_parent_cat = None
        
        self.user_ad_count = None
        self.user_mean_price = None
        self.user_cat_count = None
        
        self.feature_names = []

    def _fit_text(self, texts: pd.Series):
        print("Fitting TF-IDF and SVD...")
        self.svd_word.fit(self.tfidf_word.fit_transform(texts))
        self.svd_char.fit(self.tfidf_char.fit_transform(texts))
        
        print("Training fastText... (this may take a few minutes)")
        with TemporaryDirectory() as tmp:
            corpus = Path(tmp) / "corpus.txt"
            with corpus.open("w", encoding="utf-8") as f:
                for text in texts:
                    f.write(text + "\n")
            self.w2v_model = fasttext.train_unsupervised(
                str(corpus), model="skipgram", dim=100, epoch=5, minCount=5
            )

    def __getstate__(self):
        state = self.__dict__.copy()
        if self.w2v_model is not None:
            with TemporaryDirectory() as tmp:
                path = Path(tmp) / "model.bin"
                self.w2v_model.save_model(str(path))
                state["w2v_model_bytes"] = path.read_bytes()
            del state["w2v_model"]
        return state

    def __setstate__(self, state):
        if "w2v_model_bytes" in state:
            with TemporaryDirectory() as tmp:
                path = Path(tmp) / "model.bin"
                path.write_bytes(state.pop("w2v_model_bytes"))
                state["w2v_model"] = fasttext.load_model(str(path))
        self.__dict__.update(state)

    def fit(self, train_df: pd.DataFrame):
        self.history_end = pd.to_datetime(train_df["activation_date"]).max().normalize()
        texts = _combine_text(train_df)
        self._fit_text(texts)
        
        print("Calculating price and user statistics...")
        self.categories_by_parent = train_df.groupby("parent_category_name")["category_name"].unique().to_dict()
        self.median_price_cat = train_df.groupby("category_name")["price"].median().to_dict()
        self.median_price_parent_cat = train_df.groupby("parent_category_name")["price"].median().to_dict()
        
        # Считаем User-фичи
        self.user_ad_count = train_df.groupby("user_id").size().to_dict()
        self.user_mean_price = train_df.groupby("user_id")["price"].mean().to_dict()
        self.user_cat_count = train_df.groupby("user_id")["category_name"].nunique().to_dict()
        
        return self

    def fit_transform(self, df):
        self.fit(df)
        result = self._transform(df, prior_day_statistics(df))
        self.feature_names = list(result.columns)
        return result

    def transform(self, df):
        return self._transform(df, None)

    def _transform(self, df, history):
        out = pd.DataFrame(index=df.index)
        
        # Числовые признаки
        out["price_log"] = np.log1p(df["price"].fillna(0))
        out["price_is_missing"] = df["price"].isna().astype(int)
        out["desc_is_missing"] = df["description"].isna().astype(int)
        out["param_2_is_missing"] = df["param_2"].isna().astype(int)
        out["param_3_is_missing"] = df["param_3"].isna().astype(int)
        out["image_top_1_is_missing"] = df["image_top_1"].isna().astype(int)
        out["has_image"] = df["image"].notna().astype(int)
        
        out["title_len"] = df["title"].fillna("").str.len()
        out["desc_len"] = df["description"].fillna("").str.len()
        out["title_words"] = df["title"].fillna("").str.split().str.len()
        out["desc_words"] = df["description"].fillna("").str.split().str.len()
        
        d = pd.to_datetime(df["activation_date"])
        out["month"] = d.dt.month
        out["day_of_week"] = d.dt.day_of_week 
        out["day"] = d.dt.day
        out["item_seq_number"] = df["item_seq_number"]

        if history is None:
            med_cat = df["category_name"].map(self.median_price_cat)
            med_parent = df["parent_category_name"].map(self.median_price_parent_cat)
            ads = df["user_id"].map(self.user_ad_count)
            mean_price = df["user_id"].map(self.user_mean_price)
            categories = df["user_id"].map(self.user_cat_count)
        else:
            med_cat, med_parent = history["median_cat"], history["median_parent"]
            ads, mean_price, categories = history["ads"], history["mean_price"], history["categories"]
        out["price_to_median_cat"] = df["price"] / med_cat.replace(0, np.nan)
        out["price_to_median_parent"] = df["price"] / med_parent.replace(0, np.nan)
        out["user_ad_count"] = ads.fillna(0)
        out["user_mean_price_log"] = np.log1p(mean_price)
        out["user_cat_count"] = categories.fillna(0)

        for col in CATEGORICAL_COLS:
            out[col] = df[col].astype("string").fillna("__missing__").astype("category")

        texts = _combine_text(df)
        word_svd = self.svd_word.transform(self.tfidf_word.transform(texts))
        char_svd = self.svd_char.transform(self.tfidf_char.transform(texts))
        text_df = pd.DataFrame(
            np.hstack([word_svd, char_svd]),
            columns=[f"text_svd_{i}" for i in range(word_svd.shape[1] + char_svd.shape[1])],
            index=df.index,
        )
        
        print("Extracting fastText features...")
        w2v_feats = np.zeros((len(texts), 100), dtype=np.float32)
        for i, t in enumerate(tqdm(texts, desc="W2V Extraction")):
            if t.strip():
                w2v_feats[i] = self.w2v_model.get_sentence_vector(t)
                
        w2v_df = pd.DataFrame(
            w2v_feats,
            columns=[f"w2v_{i}" for i in range(w2v_feats.shape[1])],
            index=df.index,
        )
        
        return pd.concat([out, text_df, w2v_df], axis=1)