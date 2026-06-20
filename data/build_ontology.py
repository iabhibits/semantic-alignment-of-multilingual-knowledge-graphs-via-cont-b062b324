"""Generate a harder OAEI-MultiFarm-style bilingual (EN/DE) ontology pair.

The synthetic ontology deliberately reproduces the difficulty characteristics
the paper reports in its error analysis (Sec. III-B):

  * Near-synonym confusion (42% of FPs): taxonomically related distractors such
    as College vs. University, Stream vs. River, Clinic vs. Hospital.
  * Structural divergence (28%): equivalent entities placed at different levels
    of the class hierarchy in the two ontologies.
  * Lexical gaps (18%): concepts whose labels are non-cognate across languages
    (Hospital/Krankenhaus, Newspaper/Zeitung) and a few EN-only / DE-only
    classes with no gold counterpart.
  * Metadata sparsity (12%): some entities have empty/short comments, so
    verbalization has little to work with.

This keeps the reproduction self-contained (no external OAEI download, no Java
HermiT) while still exercising every pipeline component so the ablation in
Table II differentiates them — instead of the toy set where everything is
trivially F1=1.0.

Each entity carries: id, label, parent (subclass-of), comment.
`reasoning_axioms` lists subClassOf edges HermiT-style reasoning would
materialize (used by the reasoning-enrichment component).
"""

import json
import os

# (label_en, label_de, parent_en, parent_de, comment_en, comment_de)
ALIGNED = [
    ("University", "Universit\u00e4t", "EducationalInstitution", "Bildungseinrichtung",
     "An institution of higher education that awards academic degrees.",
     "Eine Einrichtung der h\u00f6heren Bildung, die akademische Grade verleiht."),
    ("School", "Schule", "EducationalInstitution", "Bildungseinrichtung",
     "An institution where children receive primary or secondary education.",
     "Eine Einrichtung, in der Kinder Grund- oder Sekundarbildung erhalten."),
    ("Hospital", "Krankenhaus", "HealthInstitution", "Gesundheitseinrichtung",
     "An institution providing medical and surgical treatment to patients.",
     "Eine Einrichtung, die Patienten medizinische und chirurgische Behandlung bietet."),
    ("Library", "Bibliothek", "CulturalInstitution", "Kultureinrichtung",
     "A collection of books and resources available for reading or borrowing.",
     "Eine Sammlung von B\u00fcchern und Ressourcen zum Lesen oder Ausleihen."),
    ("Museum", "Museum", "CulturalInstitution", "Kultureinrichtung",
     "A building where objects of historical or artistic interest are exhibited.",
     "Ein Geb\u00e4ude, in dem Objekte von historischem oder k\u00fcnstlerischem Interesse ausgestellt werden."),
    ("River", "Fluss", "BodyOfWater", "Gew\u00e4sser",
     "A large natural stream of water flowing toward an ocean, lake, or sea.",
     "Ein gro\u00dfer nat\u00fcrlicher Wasserlauf, der zu einem Meer, See oder Ozean flie\u00dft."),
    ("Lake", "See", "BodyOfWater", "Gew\u00e4sser",
     "A large body of water surrounded by land.",
     "Ein gro\u00dfes von Land umgebenes Gew\u00e4sser."),
    ("Mountain", "Berg", "Landform", "Landform",
     "A large natural elevation of the earth's surface rising abruptly.",
     "Eine gro\u00dfe nat\u00fcrliche Erhebung der Erdoberfl\u00e4che."),
    ("Airport", "Flughafen", "TransportFacility", "Verkehrsanlage",
     "A complex of runways and buildings for the takeoff and landing of aircraft.",
     "Eine Anlage f\u00fcr Start und Landung von Flugzeugen."),
    ("Station", "Bahnhof", "TransportFacility", "Verkehrsanlage",
     "A stopping place for trains where passengers board and alight.",
     "Ein Haltepunkt f\u00fcr Z\u00fcge, an dem Fahrg\u00e4ste ein- und aussteigen."),
    ("Company", "Unternehmen", "Organisation", "Organisation",
     "A commercial business that produces or sells goods or services.",
     "Ein kommerzielles Gesch\u00e4ft, das Waren oder Dienstleistungen anbietet."),
    ("Bank", "Bank", "Organisation", "Organisation",
     "A financial institution that accepts deposits and provides loans.",
     "Ein Finanzinstitut, das Einlagen annimmt und Kredite vergibt."),
    ("Newspaper", "Zeitung", "PublishedWork", "Druckwerk",
     "A printed publication containing news, articles, and advertisements.",
     "Eine gedruckte Publikation mit Nachrichten, Artikeln und Werbung."),
    ("Book", "Buch", "PublishedWork", "Druckwerk",
     "A written or printed work consisting of bound pages.",
     "Ein geschriebenes oder gedrucktes Werk aus gebundenen Seiten."),
    ("Film", "Film", "Work", "Werk",
     "A story recorded as moving images shown in a cinema or on television.",
     "Eine als bewegte Bilder aufgezeichnete Geschichte f\u00fcr Kino oder Fernsehen."),
    ("Song", "Lied", "Work", "Werk",
     "A short musical composition with words intended to be sung.",
     "Eine kurze musikalische Komposition mit Text zum Singen."),
    ("Painter", "Maler", "Artist", "K\u00fcnstler",
     "An artist who creates pictures using paint.",
     "Ein K\u00fcnstler, der Bilder mit Farbe schafft."),
    ("Writer", "Schriftsteller", "Artist", "K\u00fcnstler",
     "A person who writes books, stories, or articles as an occupation.",
     "Eine Person, die beruflich B\u00fccher, Geschichten oder Artikel schreibt."),
    ("Scientist", "Wissenschaftler", "Person", "Person",
     "A person who studies the natural or physical world through research.",
     "Eine Person, die die nat\u00fcrliche Welt durch Forschung untersucht."),
    ("Politician", "Politiker", "Person", "Person",
     "A person active in party politics or holding elected office.",
     "Eine Person, die in der Parteipolitik aktiv ist oder ein Amt innehat."),
    ("City", "Stadt", "Settlement", "Siedlung",
     "A large and permanent human settlement with infrastructure.",
     "Eine gro\u00dfe und dauerhafte menschliche Siedlung mit Infrastruktur."),
    ("Village", "Dorf", "Settlement", "Siedlung",
     "A small settlement, usually in a rural area, smaller than a town.",
     "Eine kleine Siedlung, meist l\u00e4ndlich, kleiner als eine Stadt."),
    # --- metadata-sparse pairs: short / empty comments (12% errors) ---
    ("Bridge", "Br\u00fccke", "Structure", "Bauwerk", "", ""),
    ("Tower", "Turm", "Structure", "Bauwerk", "A tall narrow structure.", "Ein hohes schmales Bauwerk."),
    ("Stadium", "Stadion", "SportsFacility", "Sportanlage", "", ""),
]

# Near-synonym DISTRACTORS: present on ONE side only, taxonomically close to a
# real concept, no gold match -> they tempt false positives (42% of FPs).
EN_ONLY = [
    ("College", "EducationalInstitution",
     "An institution providing tertiary education, often vocational."),
    ("Clinic", "HealthInstitution",
     "A small healthcare facility for outpatient medical treatment."),
    ("Stream", "BodyOfWater",
     "A small narrow river or brook flowing through the countryside."),
    ("Journalist", "Person",
     "A person who writes news reports for newspapers or broadcasts."),
]
DE_ONLY = [
    ("Hochschule", "Bildungseinrichtung",
     "Eine Einrichtung der terti\u00e4ren Bildung, oft berufsbezogen."),
    ("Klinik", "Gesundheitseinrichtung",
     "Eine kleine Gesundheitseinrichtung f\u00fcr ambulante Behandlung."),
    ("Bach", "Gew\u00e4sser",
     "Ein kleiner schmaler Wasserlauf, der durch die Landschaft flie\u00dft."),
    ("Journalist", "Person",
     "Eine Person, die Nachrichtenberichte f\u00fcr Zeitungen schreibt."),
]

# Structural divergence: re-parent a few DE entities to a DIFFERENT hierarchy
# level than their EN counterpart (28% of errors). Maps de-label -> new parent.
DE_REPARENT = {
    "Universit\u00e4t": "Organisation",   # EN under EducationalInstitution
    "Berg": "Gew\u00e4sser",             # EN Mountain under Landform (wrong-ish parent)
    "Maler": "Person",                   # EN Painter under Artist
}


def slug(s):
    return s.replace(" ", "")


def build():
    src, tgt, gold = [], [], []
    # subClassOf grandparent edges -> what HermiT-style reasoning materializes.
    en_super = {
        "EducationalInstitution": "Institution", "HealthInstitution": "Institution",
        "CulturalInstitution": "Institution", "BodyOfWater": "NaturalPlace",
        "Landform": "NaturalPlace", "TransportFacility": "Infrastructure",
        "Structure": "Infrastructure", "SportsFacility": "Infrastructure",
        "Organisation": "Agent", "Person": "Agent", "Artist": "Person",
        "PublishedWork": "Work", "Settlement": "Place",
    }
    de_super = {
        "Bildungseinrichtung": "Institution", "Gesundheitseinrichtung": "Institution",
        "Kultureinrichtung": "Institution", "Gew\u00e4sser": "Naturraum",
        "Landform": "Naturraum", "Verkehrsanlage": "Infrastruktur",
        "Bauwerk": "Infrastruktur", "Sportanlage": "Infrastruktur",
        "Organisation": "Agent", "Person": "Agent", "K\u00fcnstler": "Person",
        "Druckwerk": "Werk", "Siedlung": "Ort",
    }

    for en_l, de_l, en_p, de_p, en_c, de_c in ALIGNED:
        en_id, de_id = f"en:{slug(en_l)}", f"de:{slug(de_l)}"
        de_p_eff = DE_REPARENT.get(de_l, de_p)
        src.append({"id": en_id, "label": en_l, "parent": en_p, "comment": en_c,
                    "grandparent": en_super.get(en_p, "")})
        tgt.append({"id": de_id, "label": de_l, "parent": de_p_eff, "comment": de_c,
                    "grandparent": de_super.get(de_p_eff, "")})
        gold.append([en_id, de_id])

    for lbl, par, com in EN_ONLY:
        src.append({"id": f"en:{slug(lbl)}", "label": lbl, "parent": par,
                    "comment": com, "grandparent": en_super.get(par, "")})
    for lbl, par, com in DE_ONLY:
        tgt.append({"id": f"de:{slug(lbl)}", "label": lbl, "parent": par,
                    "comment": com, "grandparent": de_super.get(par, "")})

    return {
        "description": "Harder OAEI-MultiFarm-style EN/DE ontology with "
                       "near-synonym distractors, structural divergence, "
                       "lexical gaps and metadata sparsity.",
        "source_lang": "en", "target_lang": "de",
        "source_entities": src, "target_entities": tgt,
        "reference_alignment": gold,
    }


if __name__ == "__main__":
    here = os.path.dirname(os.path.abspath(__file__))
    data = build()
    out = os.path.join(here, "ontology_en_de_hard.json")
    with open(out, "w") as f:
        json.dump(data, f, indent=2, ensure_ascii=False)
    print(f"Wrote {out}: {len(data['source_entities'])} EN, "
          f"{len(data['target_entities'])} DE, "
          f"{len(data['reference_alignment'])} gold pairs.")
