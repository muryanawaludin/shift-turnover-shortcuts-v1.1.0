"""Shortcut neutralisation for SHIFT (N = N_tense o N_lex) and the shortcut probe features."""
import re
from lemminflect import getAllLemmas, getInflection

TOK = re.compile(r"[A-Za-z]+(?:'[a-z]+)?")
# N_lex: explicit departure / retrospective phrases (longest first). Replaced by a neutral space.
LEX = [r"\bno longer (?:work|working|employed|with)\b", r"\b(?:i|we) (?:left|quit|resigned)\b",
       r"\b(?:left|leaving|leave) (?:the|this) (?:company|firm|job|organi[sz]ation)\b",
       r"\bdecided to (?:leave|move on|quit)\b", r"\bmoved on\b", r"\blaid off\b", r"\blet go\b",
       r"\b(?:former|ex)[- ]?(?:employee|employer|colleague|coworker|co-worker)s?\b",
       r"\bwhen i (?:was|worked) (?:there|here)\b", r"\bwhile i (?:was|worked) (?:there|here)\b",
       r"\bduring my (?:time|tenure|stay)\b", r"\bmy time (?:there|at)\b", r"\bat the time\b", r"\bback then\b",
       r"\bused to\b", r"\bprevious (?:employer|job|company)\b", r"\bafter (?:i left|leaving)\b",
       r"\b(?:quit|resigned|resign|fired|left)\b", r"\bformer\b"]
LEX_RE = re.compile("|".join(LEX), re.I)

_cache = {}
def _verb_info(w):
    """returns (lemma or None, is_past) for a lowercase token"""
    if w in _cache: return _cache[w]
    L = getAllLemmas(w)
    lem = (L.get('AUX') or L.get('VERB') or (None,))[0]
    res = (None, False)
    if lem:
        past = set(getInflection(lem, 'VBD') or ()) | set(getInflection(lem, 'VBN') or ())
        pres = set(getInflection(lem, 'VBZ') or ()) | set(getInflection(lem, 'VBP') or ())
        if lem == 'be': past |= {'was', 'were', 'been'}; pres |= {'is', 'are', 'am'}
        AUX = {'is','are','am','was','were','been','has','have','had','does','do','did'}
        other = any(k in L for k in ('NOUN', 'ADJ', 'ADV', 'PROPN')) and w not in AUX and w != 'left'
        is_past = (w in past) and not other and w != lem
        if is_past or (w in pres and not other):
            res = (lem, is_past)
    _cache[w] = res
    return res

def n_tense(text):
    def rep(m):
        w = m.group(0).lower(); lem, _ = _verb_info(w)
        return lem if lem else w
    return TOK.sub(rep, text.lower())

def neutralise(text):
    return n_tense(LEX_RE.sub(' ', str(text).lower()))

def probe_features(text):
    t = str(text).lower(); toks = TOK.findall(t)
    past = sum(_verb_info(w)[1] for w in toks)
    return past, len(LEX_RE.findall(t)), len(toks)

def flip_tense(text):
    """Counterfactual F: past verb forms -> present (3sg/base), present -> past (VBD). Content words untouched."""
    def rep(m):
        w = m.group(0); lw = w.lower(); lem, is_past = _verb_info(lw)
        if not lem: return w
        if is_past:
            if lem == 'be': return 'are' if lw == 'were' else 'is'
            return 'has' if lem == 'have' else lem
        if lem == 'be': return {'is': 'was', 'am': 'was', 'are': 'were'}.get(lw, lw)
        f = getInflection(lem, 'VBD'); return f[0] if f else lw
    return TOK.sub(rep, str(text))
