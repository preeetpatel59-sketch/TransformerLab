import re
from functools import reduce
from collections import Counter, defaultdict

# Pre-tokenization pattern: contractions, spaced words, spaced punctuation runs, whitespace.
_SPLIT_RE = re.compile(r"""'(?:[sdmt]|ll|ve|re)| ?\w+| ?[^\s\w]+|\s+""", re.UNICODE)
_SPECIALS = ["<pad>", "<unk>", "<bos>", "<eos>"]


def _pretokenize(text):
    return _SPLIT_RE.findall(text)


class BPETokenizer:
    def __init__(self, merges, vocab, special_tokens):
        # merges: dict {(id_a, id_b): new_id}; ranked implicitly by new_id order.
        self.merges = merges
        self.vocab = vocab                      # id -> bytes
        self.special_tokens = special_tokens
        self._rank = {pair: new_id for pair, new_id in merges.items()}
        self.vocab_size = len(vocab)

    def get_vocab_size(self):
        return self.vocab_size

    def _encode_chunk(self, chunk_bytes):
        ids = list(chunk_bytes)
        if len(ids) < 2:
            return ids

        def _fuse(seq, _):
            
            pairs = set(zip(seq, seq[1:]))
            if not pairs:
                return seq  # fully reduced (length < 2) -> nothing to do
            candidate = min(pairs, key=lambda p: self._rank.get(p, 1 << 30))
            if candidate not in self._rank:
                return seq  # nothing left to merge -> reduce becomes a no-op
            new_id, out, i, n = self._rank[candidate], [], 0, len(seq)
            while i < n:
                if i < n - 1 and (seq[i], seq[i + 1]) == candidate:
                    out.append(new_id); i += 2
                else:
                    out.append(seq[i]); i += 1
            return out

       
        return reduce(_fuse, range(len(ids)), ids)

    def encode(self, text):
        pieces = (self._encode_chunk(chunk.encode("utf-8")) for chunk in _pretokenize(text))
        return [tok for piece in pieces for tok in piece]

    def decode(self, ids):
        blob = b"".join(self.vocab.get(i, b"") for i in ids)
        return blob.decode("utf-8", errors="replace")


def train_tokenizer(train_text: str, vocab_size: int):
    """Train the byte-level BPE tokenizer on ``train_text`` up to ``vocab_size`` tokens."""
    special_tokens = list(_SPECIALS)
    base = 256
    n_specials = len(special_tokens)
    target_merges = max(0, vocab_size - base - n_specials)

    
    word_freq = Counter(_pretokenize(train_text))
    words = [[list(w.encode("utf-8")), f] for w, f in word_freq.items()]

    pair_counts = Counter()
    pair_where = defaultdict(set)  # pair -> set of word indices currently containing it

    def _rescore(index, sign):
        sym, freq = words[index]
        for pair, occ in Counter(zip(sym, sym[1:])).items():
            pair_counts[pair] += sign * freq * occ
            (pair_where[pair].add if sign > 0 else pair_where[pair].discard)(index)

    for i in range(len(words)):
        _rescore(i, +1)

    vocab = {i: bytes([i]) for i in range(base)}
    merges = {}
    next_id = base + n_specials  # reserve ids [256 .. 256+n_specials) for specials

    for _ in range(target_merges):
        # Drop stale non-positive entries, then take the current most frequent pair.
        stale = [p for p, c in pair_counts.items() if c <= 0]
        for p in stale:
            del pair_counts[p]
        if not pair_counts:
            break
        best = max(pair_counts, key=pair_counts.get)

        new_id = next_id
        next_id += 1
        merges[best] = new_id
        vocab[new_id] = vocab[best[0]] + vocab[best[1]]

        a, b = best
        for index in list(pair_where.get(best, ())):
            sym, freq = words[index]
            _rescore(index, -1)  # remove this word's old contributions
            merged, i, n = [], 0, len(sym)
            while i < n:
                if i < n - 1 and sym[i] == a and sym[i + 1] == b:
                    merged.append(new_id); i += 2
                else:
                    merged.append(sym[i]); i += 1
            words[index][0] = merged
            _rescore(index, +1)  # add the merged word's new contributions
        pair_counts.pop(best, None)
        pair_where.pop(best, None)

    # Give the special tokens their reserved ids so vocab_size is exact and stable.
    for offset, tok in enumerate(special_tokens):
        vocab[base + offset] = tok.encode("utf-8")

    return BPETokenizer(merges, vocab, special_tokens)
