"""Country names, their common aliases, and the regions they belong to.

Used only to (a) write one spelling per country ("UK" -> "United Kingdom") and (b) check a row
against a filter from the request ("European companies" -> country must be in Europe). It never adds
a value: the country always comes from the scraped page.
"""

from __future__ import annotations

import re

# canonical name -> aliases (lowercase, punctuation removed by _key)
COUNTRIES: dict[str, list[str]] = {
    # Europe
    "Albania": [], "Andorra": [], "Austria": ["österreich"], "Belarus": [], "Belgium": ["belgique", "belgië"],
    "Bosnia and Herzegovina": ["bosnia"], "Bulgaria": [], "Croatia": [], "Cyprus": [],
    "Czech Republic": ["czechia"], "Denmark": [], "Estonia": [], "Finland": [], "France": [],
    "Germany": ["deutschland"], "Greece": [], "Hungary": [], "Iceland": [], "Ireland": ["republic of ireland"],
    "Italy": ["italia"], "Kosovo": [], "Latvia": [], "Liechtenstein": [], "Lithuania": [], "Luxembourg": [],
    "Malta": [], "Moldova": [], "Monaco": [], "Montenegro": [], "Netherlands": ["the netherlands", "holland"],
    "North Macedonia": ["macedonia", "северна македонија", "македонија"], "Norway": [], "Poland": ["polska"],
    "Portugal": [], "Romania": [], "Russia": ["russian federation"], "San Marino": [], "Serbia": [],
    "Slovakia": [], "Slovenia": [], "Spain": ["españa"], "Sweden": [], "Switzerland": ["schweiz", "suisse"],
    "Ukraine": [], "United Kingdom": ["uk", "u k", "great britain", "britain", "england", "scotland", "wales",
                                      "northern ireland", "gb"],
    "Vatican City": ["vatican"],
    # Americas
    "United States": ["us", "u s", "usa", "u s a", "united states of america"],
    "Canada": [], "Mexico": [], "Brazil": ["brasil"], "Argentina": [], "Chile": [], "Colombia": [], "Peru": [],
    # Asia / Middle East
    "China": ["prc", "people s republic of china"], "Japan": [], "South Korea": ["korea", "republic of korea"],
    "Taiwan": [], "Hong Kong": [], "India": ["ind"], "Singapore": [], "Israel": [], "Turkey": ["türkiye"],
    "United Arab Emirates": ["uae"], "Saudi Arabia": [], "Indonesia": [], "Vietnam": ["viet nam"],
    "Thailand": [], "Malaysia": [], "Philippines": [], "Pakistan": [], "Iran": [],
    # Oceania / Africa
    "Australia": [], "New Zealand": [],
    "South Africa": ["republic of south africa", "rsa", "јужна африка", "јужноафриканска република", "јар"], "Nigeria": [], "Egypt": [], "Kenya": [],
    "Morocco": [],
}

_EU = {"Austria", "Belgium", "Bulgaria", "Croatia", "Cyprus", "Czech Republic", "Denmark", "Estonia", "Finland",
       "France", "Germany", "Greece", "Hungary", "Ireland", "Italy", "Latvia", "Lithuania", "Luxembourg", "Malta",
       "Netherlands", "Poland", "Portugal", "Romania", "Slovakia", "Slovenia", "Spain", "Sweden"}
_EUROPE = set(list(COUNTRIES)[: list(COUNTRIES).index("Vatican City") + 1])

REGIONS: dict[str, set[str]] = {
    "europe": _EUROPE,
    "european union": _EU,
    "eu": _EU,
    "north america": {"United States", "Canada", "Mexico"},
    "south america": {"Brazil", "Argentina", "Chile", "Colombia", "Peru"},
    "latin america": {"Mexico", "Brazil", "Argentina", "Chile", "Colombia", "Peru"},
    "asia": {"China", "Japan", "South Korea", "Taiwan", "Hong Kong", "India", "Singapore", "Israel",
             "United Arab Emirates", "Saudi Arabia", "Indonesia", "Vietnam", "Thailand", "Malaysia",
             "Philippines", "Pakistan", "Iran", "Turkey"},
    "middle east": {"Israel", "United Arab Emirates", "Saudi Arabia", "Iran", "Turkey", "Egypt"},
    "africa": {"South Africa", "Nigeria", "Egypt", "Kenya", "Morocco"},
    "oceania": {"Australia", "New Zealand"},
}

# Words in a request that mean "only this region" (English and Macedonian).
REGION_WORDS: dict[str, str] = {
    "european": "europe", "europe": "europe", "европски": "europe", "европска": "europe",
    "европско": "europe", "европа": "europe", "eu": "european union",
    "asian": "asia", "азиски": "asia", "азија": "asia",
    "african": "africa", "африкански": "africa",
    "north american": "north america", "south american": "south america", "latin american": "latin america",
    "middle eastern": "middle east",
}


# Words that name ONE country ("South African phones"). Checked before the region words, so that
# "South African" is South Africa, not all of Africa (2026-12-17: 14 of 21 phones were dropped).
COUNTRY_WORDS: dict[str, str] = {
    "south african": "South Africa", "јужноафрикански": "South Africa", "јужноафриканска": "South Africa",
    "јужноафриканско": "South Africa", "јужноафриканските": "South Africa",
    "german": "Germany", "french": "France", "british": "United Kingdom",
    "italian": "Italy", "spanish": "Spain", "dutch": "Netherlands", "swiss": "Switzerland",
    "swedish": "Sweden", "norwegian": "Norway", "danish": "Denmark", "finnish": "Finland", "polish": "Poland",
    "irish": "Ireland", "canadian": "Canada", "mexican": "Mexico", "brazilian": "Brazil",
    "japanese": "Japan", "chinese": "China", "south korean": "South Korea", "korean": "South Korea",
    "indian": "India", "australian": "Australia", "nigerian": "Nigeria", "kenyan": "Kenya",
    "egyptian": "Egypt", "macedonian": "North Macedonia", "македонски": "North Macedonia",
    "македонска": "North Macedonia", "германски": "Germany",
}

# Country web domains (sites in that country). Generic-use endings (.co, .io, .me, .tv, .ai) are left out.
CC_TLDS: dict[str, str] = {
    "za": "South Africa", "uk": "United Kingdom", "de": "Germany", "fr": "France", "it": "Italy", "es": "Spain",
    "nl": "Netherlands", "be": "Belgium", "at": "Austria", "ch": "Switzerland", "se": "Sweden", "no": "Norway",
    "dk": "Denmark", "fi": "Finland", "pl": "Poland", "ie": "Ireland", "pt": "Portugal", "gr": "Greece",
    "cz": "Czech Republic", "hu": "Hungary", "ro": "Romania", "bg": "Bulgaria", "hr": "Croatia", "rs": "Serbia",
    "mk": "North Macedonia", "si": "Slovenia", "sk": "Slovakia", "ca": "Canada", "mx": "Mexico", "br": "Brazil",
    "ar": "Argentina", "cl": "Chile", "pe": "Peru", "jp": "Japan", "kr": "South Korea", "cn": "China",
    "tw": "Taiwan", "hk": "Hong Kong", "in": "India", "sg": "Singapore", "il": "Israel", "tr": "Turkey",
    "ae": "United Arab Emirates", "sa": "Saudi Arabia", "id": "Indonesia", "vn": "Vietnam", "th": "Thailand",
    "my": "Malaysia", "ph": "Philippines", "pk": "Pakistan", "au": "Australia", "nz": "New Zealand",
    "ng": "Nigeria", "eg": "Egypt", "ke": "Kenya", "ma": "Morocco",
}


def domain_country(url: str | None) -> str | None:
    """'https://mybroadband.co.za/news/...' -> 'South Africa'; '.com', '.io' -> None."""
    host = re.sub(r"^[a-z]+://", "", (url or "").lower()).split("/")[0].split(":")[0]
    return CC_TLDS.get(host.rsplit(".", 1)[-1]) if "." in host else None


def _key(text: str) -> str:
    return " ".join(re.sub(r"[^\w]+", " ", text.lower()).split())


_ALIAS: dict[str, str] = {}
for _name, _aliases in COUNTRIES.items():
    for _a in [_name, *_aliases]:
        _ALIAS[_key(_a)] = _name


def canonical_country(value: str | None) -> str | None:
    """'UK' -> 'United Kingdom'. Returns None when the whole value is not one known country."""
    if not value:
        return None
    return _ALIAS.get(_key(value))


def countries_in(value: str | None) -> set[str]:
    """All known countries named in a free-text value: 'Bangalore, IND, US' -> {'India', 'United States'}."""
    if not value:
        return set()
    whole = canonical_country(value)
    if whole:
        return {whole}
    words = _key(value).split()
    found: set[str] = set()
    for n in (4, 3, 2, 1):
        for i in range(len(words) - n + 1):
            hit = _ALIAS.get(" ".join(words[i:i + n]))
            # 2-letter aliases ("us", "uk", "gb") only count when written in capitals in the value
            if hit and (n > 1 or len(words[i]) > 2 or re.search(rf"\b{re.escape(words[i].upper())}\b", value)):
                found.add(hit)
    return found


def expand_region(value: str) -> set[str] | None:
    """'Europe' / 'European' -> set of countries; None when the value is not a region."""
    k = _key(value)
    k = REGION_WORDS.get(k, k)
    return REGIONS.get(k)


def regions_in_query(query: str) -> list[str]:
    """Region names a request restricts to: 'European companies ...' -> ['europe']."""
    q = " " + _key(query) + " "
    for word in sorted(COUNTRY_WORDS, key=len, reverse=True):  # "south african" is not "african"
        q = q.replace(f" {word} ", " ")
    found = []
    for word, region in sorted(REGION_WORDS.items(), key=lambda kv: -len(kv[0])):
        if word == "eu":
            if re.search(r"\bEU\b", query):
                found.append(region)
            continue
        if f" {word} " in q and region not in found:
            found.append(region)
    return found


_PLACE_WORDS = ("country", "nation", "headquarter", "location", "based", "region", "market")


def place_field(names: list[str]) -> str | None:
    """The column that holds a country, if any: 'country', 'hq_country', 'headquarters'..."""
    return next((n for w in _PLACE_WORDS for n in names if w in n), None)


_PREP = r"(?i:in|from|at|within|inside|across|for|во|од|на|за|низ)"
_LINK = r"(?:(?i:the)\s+)?(?:\w+\s+(?i:and|or|и|или)\s+(?:(?i:the)\s+)?)?"


def _alias_pattern(alias: str) -> str:
    # 2-3 letter aliases (US, UK, RSA) only in capitals: "in us" is not the United States
    if len(alias) <= 3 and alias.isascii():
        return re.escape(alias.upper())
    return "(?i:" + r"\s+".join(re.escape(w) for w in alias.split()) + ")"


def countries_in_query(query: str) -> list[str]:
    """Countries a request restricts to: 'release dates in South Africa' and 'South African phones'
    -> ['South Africa']. A country written after in/from/at... wins over a country adjective, and an
    adjective is ignored when the request names another place after in/from ('Italian restaurants in
    London' is not a request about Italy)."""
    words = " ".join(re.sub(r"[^\w]+", " ", query).split())
    hits: list[tuple[int, str]] = []
    for alias, country in _ALIAS.items():
        m = re.search(rf"\b{_PREP}\s+{_LINK}{_alias_pattern(alias)}\b", words)
        if m:
            hits.append((m.end(), country))
    found = list(dict.fromkeys(c for _, c in sorted(hits)))
    if found or re.search(rf"\b{_PREP}\s+(?:the\s+)?[A-ZА-Ш]", words):
        return found
    q = " " + _key(query) + " "
    for word in sorted(COUNTRY_WORDS, key=len, reverse=True):
        if f" {word} " in q and COUNTRY_WORDS[word] not in found:
            found.append(COUNTRY_WORDS[word])
            q = q.replace(f" {word} ", " ")
    return found
