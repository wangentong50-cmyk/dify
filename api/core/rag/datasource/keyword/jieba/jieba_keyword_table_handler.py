import re
import unicodedata
from collections.abc import Callable
from operator import itemgetter
from typing import cast


class JiebaKeywordTableHandler:
    def __init__(self):
        from core.rag.datasource.keyword.jieba.stopwords import STOPWORDS

        tfidf = self._load_tfidf_extractor()
        tfidf.stop_words = STOPWORDS  # type: ignore[attr-defined]
        self._tfidf = tfidf

    def _load_tfidf_extractor(self):
        """
        Load jieba TFIDF extractor with fallback strategy.

        Loading Flow:
        ┌─────────────────────────────────────────────────────────────────────┐
        │                      jieba.analyse.default_tfidf                    │
        │                              exists?                                │
        └─────────────────────────────────────────────────────────────────────┘
                           │                              │
                          YES                            NO
                           │                              │
                           ▼                              ▼
                ┌──────────────────┐       ┌──────────────────────────────────┐
                │  Return default  │       │   jieba.analyse.TFIDF exists?    │
                │      TFIDF       │       └──────────────────────────────────┘
                └──────────────────┘                │                │
                                                   YES              NO
                                                    │                │
                                                    │                ▼
                                                    │   ┌────────────────────────────┐
                                                    │   │  Try import from          │
                                                    │   │  jieba.analyse.tfidf.TFIDF │
                                                    │   └────────────────────────────┘
                                                    │          │            │
                                                    │        SUCCESS      FAILED
                                                    │          │            │
                                                    ▼          ▼            ▼
                                        ┌────────────────────────┐    ┌─────────────────┐
                                        │  Instantiate TFIDF()   │    │  Build fallback │
                                        │  & cache to default    │    │  _SimpleTFIDF   │
                                        └────────────────────────┘    └─────────────────┘
        """
        import jieba.analyse  # type: ignore

        tfidf = getattr(jieba.analyse, "default_tfidf", None)
        if tfidf is not None:
            return tfidf

        tfidf_class = getattr(jieba.analyse, "TFIDF", None)
        if tfidf_class is None:
            try:
                from jieba.analyse.tfidf import TFIDF  # type: ignore

                tfidf_class = TFIDF
            except Exception:
                tfidf_class = None

        if tfidf_class is not None:
            tfidf = tfidf_class()
            jieba.analyse.default_tfidf = tfidf  # type: ignore[attr-defined]
            return tfidf

        return self._build_fallback_tfidf()

    @staticmethod
    def _build_fallback_tfidf():
        """Fallback lightweight TFIDF for environments missing jieba's TFIDF."""
        import jieba  # type: ignore

        from core.rag.datasource.keyword.jieba.stopwords import STOPWORDS

        class _SimpleTFIDF:
            def __init__(self):
                self.stop_words = STOPWORDS
                self._lcut = getattr(jieba, "lcut", None)

            def extract_tags(self, sentence: str, top_k: int | None = 20, **kwargs):
                # Basic frequency-based keyword extraction as a fallback when TF-IDF is unavailable.
                top_k = cast(int | None, kwargs.pop("topK", top_k))
                if top_k is None:
                    top_k = 20
                cut = getattr(jieba, "cut", None)
                if self._lcut:
                    tokens = self._lcut(sentence)
                elif callable(cut):
                    tokens = list(cast(Callable[[str], list[str]], cut)(sentence))
                else:
                    tokens = re.findall(r"\w+", sentence)

                words = [w for w in tokens if w and w not in self.stop_words]
                freq: dict[str, int] = {}
                for w in words:
                    freq[w] = freq.get(w, 0) + 1

                sorted_words = sorted(freq.items(), key=itemgetter(1), reverse=True)
                if top_k is not None:
                    sorted_words = sorted_words[:top_k]

                return [item[0] for item in sorted_words]

        return _SimpleTFIDF()

    def extract_keywords(self, text: str, max_keywords_per_chunk: int | None = 10) -> set[str]:
        """Extract keywords with JIEBA tfidf.

        jieba only groups Han characters and ASCII letters/digits, so words in
        other scripts (Arabic, Cyrillic, Greek, ...) come out as one-character
        tokens that TF-IDF drops, and accented Latin words are cut at the
        accent. Supplement the TF-IDF result with whole Unicode words jieba
        cannot group, and drop TF-IDF fragments of those words (``caf`` for
        ``café``) so the index and the query agree on whole words.
        """
        limit = max_keywords_per_chunk or 10
        keywords = self._tfidf.extract_tags(
            sentence=text,
            topK=limit,
        )
        # jieba.analyse.extract_tags returns an untyped list when withFlag is False by default.
        keywords = cast(list[str], keywords)

        supplemental = self._unicode_word_keywords(text, limit)
        if supplemental:
            keywords = [
                keyword
                for keyword in keywords
                if not any(keyword != word and keyword in word for word in supplemental)
            ]
            keywords.extend(word for word in supplemental if word not in keywords)

        return set(self._expand_tokens_with_subtokens(set(keywords)))

    @staticmethod
    def _unicode_word_keywords(text: str, limit: int) -> list[str]:
        """Whole words containing non-ASCII, non-CJK letters, by frequency.

        ASCII words and CJK text are left to jieba TF-IDF, which already
        groups them; only scripts jieba splits into single characters (or
        cuts at an accent) are recovered here. NFC normalization keeps
        decomposed accents attached to their base letter.
        """
        from core.rag.datasource.keyword.jieba.stopwords import STOPWORDS

        counts: dict[str, int] = {}
        for token in re.findall(r"[^\W\d_]+", unicodedata.normalize("NFC", text)):
            if len(token) < 2 or token in STOPWORDS:
                continue
            if not any(ord(char) > 127 and not JiebaKeywordTableHandler._is_cjk(char) for char in token):
                continue
            counts[token] = counts.get(token, 0) + 1

        # Stable sort: equal frequencies keep first-occurrence order.
        ranked = sorted(counts, key=lambda token: counts[token], reverse=True)
        return ranked[:limit]

    @staticmethod
    def _is_cjk(char: str) -> bool:
        code = ord(char)
        return (
            0x3040 <= code <= 0x30FF  # Hiragana and Katakana
            or 0x3400 <= code <= 0x4DBF  # CJK Unified Ideographs Extension A
            or 0x4E00 <= code <= 0x9FFF  # CJK Unified Ideographs
            or 0xAC00 <= code <= 0xD7AF  # Hangul Syllables
            or 0xF900 <= code <= 0xFAFF  # CJK Compatibility Ideographs
        )

    def _expand_tokens_with_subtokens(self, tokens: set[str]) -> set[str]:
        """Get subtokens from a list of tokens., filtering for stopwords."""
        from core.rag.datasource.keyword.jieba.stopwords import STOPWORDS

        results = set()
        for token in tokens:
            results.add(token)
            sub_tokens = re.findall(r"\w+", token)
            if len(sub_tokens) > 1:
                results.update({w for w in sub_tokens if w not in STOPWORDS})

        return results
