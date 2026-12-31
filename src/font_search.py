"""Rank local faces by the shape of the actual English line before fitting outlines."""

import json
from pathlib import Path
import re

import cv2
import numpy as np

import native
from vector_type import Fonts, Typesetter, cosine, covered, faithful, form_text


def usable(result, ink):
    if result is None or result[1]["score"] < .94:
        return False
    draw = result[0] > 127
    return covered(ink, draw) and covered(draw, ink) and faithful(ink, draw)


def other_cut(family, base, named=()):
    """Another edition of the base font itself: nearly the same letters, so it would win lines at random."""
    plain = lambda name: re.sub(r"^cc|[^a-z0-9]", "", name.lower())
    return family != base and family not in named and plain(family) == plain(base)


def new_voices_of(catalog, series):
    path = catalog.with_name(f"voices-{series}.json")
    return json.loads(path.read_text()) if series and path.is_file() else dict(faces=[], dialogue=[])


class FontSearch:
    def __init__(self, inventory, primary, profiles, *, dialogue_only=False):
        catalog = Path(inventory).resolve()
        seen = set(primary.fonts.face_hashes)
        self.faces = []
        content = json.loads(catalog.read_text())
        # Voices which turned up in later chapters of the series.
        later = new_voices_of(catalog, primary.series)
        content["faces"] = content["faces"] + later["faces"]
        spoken = content.setdefault("dialogue", {}).get(primary.series, ())
        content["dialogue"][primary.series] = list(dict.fromkeys([*spoken, *later["dialogue"]]))
        # Optional exact face for condensed narration, confirmed per series.
        # A lookalike from another publisher's book must not pass as exact.
        self.caption = None
        if not dialogue_only and (item := content.get("captions", {}).get(primary.series)):
            file = (catalog.parent / item["path"]).resolve()
            if not file.is_relative_to(catalog.parent) or file.suffix.lower() not in (".ttf", ".otf"):
                raise ValueError("Expected a local caption font")
            # The printed cut can have taller ascenders than the one at hand.
            self.caption = Fonts(file, item.get("ascender"))
            if self.caption.face_hashes != [item["sha256"]]:
                raise ValueError(f"Caption font changed: {file.name}")
        # Families a series is known to letter its dialogue in, chosen per balloon.
        self.dialogue = tuple(content.get("dialogue", {}).get(primary.series, ()))
        dialogue_set = set(self.dialogue)
        for item in content["faces"]:
            if dialogue_only and item["family"] not in dialogue_set:
                continue
            digest = item["sha256"]
            if digest in seen or not item["uppercase"]:
                continue
            if other_cut(item["family"], primary.fonts.family, self.dialogue):
                continue
            file = (catalog.parent / item["path"]).resolve()
            if not file.is_relative_to(catalog.parent) or file.suffix.lower() not in (".ttf", ".otf"):
                raise ValueError("Expected a local inventory font")
            engine = Typesetter(file, series=primary.series, profiles=profiles)
            if engine.fonts.face_hashes != [digest]:
                raise ValueError(f"Inventory font changed: {file.name}")
            seen.add(digest)
            font = engine.fonts
            # Keep short glyphs hot without retaining hundreds of full-line
            # bitmaps per face during a chapter.
            font.keep(512)
            # Lowercase slots in many comics fonts are alternate capitals.
            # Only genuine lowercase faces may interpret mixed-case narration.
            ratios = [r for r in font.letter_ratios(0) if r is not None]
            mixed = len(ratios) == 9 and np.median(ratios) < .85 and not any(engine.preferences)
            if mixed:
                engine.try_forms = False
            self.faces.append((engine, mixed))

    def warm(self):
        """Draw the usual letters of every face now, so that processes split off later share them."""
        for engine, mixed in self.faces:
            chars = "ABCDEFGHIJKLMNOPQRSTUVWXYZ .,'!?-0123456789\"()/:;~" + (
                "abcdefghijklmnopqrstuvwxyz" if mixed or engine.try_forms else ""
            )
            present = "".join(ch for ch in chars if ch in engine.fonts.chars[0])
            if present:
                engine.fonts._ensure_ascii_table(0, present)

    @staticmethod
    def transcript(text, normalized):
        if normalized:
            return normalized
        text = text.strip().replace("’", "'").replace("…", "...")
        if re.fullmatch(r"[A-Za-z ,.'!?-]+", text) and sum(c.islower() for c in text) >= 3:
            return text
        return ""

    def shortlist(self, token, mixed, target, box):
        x, y, w, h = box
        size = (min(320, 13 * len(token)), 18)
        ref = np.ascontiguousarray(cv2.resize(target[y:y+h, x:x+w], size, interpolation=cv2.INTER_AREA), dtype='f')
        ref_norm = float(np.sum(ref * ref))
        ranked = []
        for engine, has_lower in self.faces:
            if mixed and not has_lower:
                continue
            font = engine.fonts
            word = token if mixed or engine.try_forms or engine.preferences[0] else token.upper()
            profile = engine.preferences[0]
            variants = [form_text(word, profile and profile["form"] == "alternate")]
            if engine.try_forms and not profile:
                variants.append(form_text(word, True))
            best = 0
            for variant in dict.fromkeys(variants):
                # Cheap cached advances for ranking only. Final fits use the
                # normal OpenType shaping, alternate forms and geometry checks.
                score = font.score_layout(0, variant, w, h, 0.65, 1.45, size[0], size[1], ref, ref_norm)
                if score is not None and score > best:
                    best = score
            if best >= .68:
                ranked.append((best, engine, word))
        return sorted(ranked, key=lambda row: -row[0])[:5]

    def select(self, primary, text, token, target, box, style, blur, ink, validate=None, *,
               skip_unbeatable=False, base=None):
        mixed = any(c.islower() for c in text)
        if base is None and not mixed and set(token) <= primary.fonts.chars[0]:
            word = token if primary.try_forms or any(primary.preferences) else token.upper()
            base = primary.fit(word, target, box, style, blur, ink)
        log = {"baseline": base[1]["score"] if base else None, "candidates": []}
        if sum(c.isalpha() for c in token) < 4:
            log["decision"] = "short line"
            return [base], log
        # Cosine similarity is at most 1.0, so no inventory candidate can beat a
        # usable baseline above 0.992 by the required 0.008 margin.
        if skip_unbeatable and usable(base, ink) and base[1]["score"] > 0.992:
            log["decision"] = "baseline"
            log["skipped_unbeatable"] = True
            return [base], log
        fits = {}
        shortlist = self.shortlist(token, mixed, target, box)
        # A rough template can miss the right weight even when it finds
        # the right family. Recheck sibling faces of strong initial matches.
        initial = len(shortlist)
        queued = {engine for _, engine, _ in shortlist}
        retry = []
        for index, (_, engine, word) in enumerate(shortlist):
            result = engine.fit(word, target, box, 0, .05, ink)
            if result is None:
                continue
            _, info = result
            if info["score"] >= .91:
                retry.append((engine, word))
            ok = usable(result, ink)
            if index < initial and ok and info["score"] >= .965:
                for sibling, lower in self.faces:
                    if sibling in queued or sibling.fonts.family != info["family"]:
                        continue
                    if mixed and not lower:
                        continue
                    sibling_word = token if mixed or sibling.try_forms or sibling.preferences[0] else token.upper()
                    shortlist.append((0, sibling, sibling_word))
                    queued.add(sibling)
            # An overweight face cannot be drawn. Let only feasible
            # alternatives compete for the margin, before changing pixels.
            rejection = validate(result) if ok and validate else None
            log["candidates"].append(dict(family=info["family"], face=info["face"],
                                          score=info["score"], intact=ok, rejected=rejection))
            if ok and not rejection:
                fits[engine] = result
        # Do not disturb a successful fit or use spacing to break a close tie.
        # Each face gets one vote even if both spacing trials fit.
        refine = not usable(base, ink) and not any(fit[1]["score"] >= .965 for fit in fits.values())
        if refine:
            for engine, word in retry:
                if not engine.fonts.plain[0] and " " not in word:
                    continue
                result = engine.fit(word, target, box, 0, .05, ink, refine_spacing=True)
                if result is None:
                    continue
                _, info = result
                ok = usable(result, ink)
                rejection = validate(result) if ok and validate else None
                log["candidates"].append(dict(family=info["family"], face=info["face"],
                                              score=info["score"], intact=ok, rejected=rejection,
                                              refined_spacing=True))
                if ok and not rejection and (engine not in fits or info["score"] > fits[engine][1]["score"]):
                    fits[engine] = result
        fits = sorted(fits.values(), key=lambda fit: -fit[1]["score"])
        if fits:
            best = fits[0][1]["score"]
            runner = fits[1][1]["score"] if len(fits) > 1 else 0
            if usable(base, ink):
                runner = max(runner, base[1]["score"])
            log["margin"] = round(best-runner, 5) if runner else None
            # The wider search has more chances to fit a wrong outline.
            if best >= (.975 if refine else .965) and best-runner >= .008:
                log["refined_spacing"] = refine
                log["decision"] = "inventory"
                return [fits[0], base], log
        log["decision"] = "baseline" if base else "abstain"
        return [base], log
