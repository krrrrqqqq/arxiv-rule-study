"""Frozen title rule: does a title announce a review, survey, overview or position paper?

kind(title, primary_category) returns "position", "survey", "review", "overview" or None.
The rule was fixed before any monthly outcome series was computed. Do not edit it in place:
a changed rule should be a new file, reported next to this one.
"""
import re

I = re.I

PEOPLE = (
    r"(?:developer|practitioner|student|user|teacher|educator|engineer|researcher|expert|scientist|professional|"
    r"participant|citizen|people|adult|patient|clinician|physician|nurse|worker|employee|employer|programmer|maintainer|"
    r"contributor|author|reviewer|librarian|undergraduate|faculty|stakeholder|household|voter|consumer|parent|children|"
    r"youth|respondent|designer|tester|player|gamer|artist|journalist|team|compan(?:y|ie)|firm|organi[sz]ation|staff|"
    r"operator|driver|farmer|resident|attitude|opinion|perception|attendee|member|communit(?:y|ie))s?"
)

# "survey" in the questionnaire, astronomical or tool sense
SV_BAD = re.compile(
    r"\bsurvey(?:s|ed|or|ors)\b(?!\s+(?:on|of)\s+(?:recent|the literature))"
    r"|survey[- ](?:data|respon|experiment|question|instrument|result|stud|sampl|research|weight|design|method|inference|"
    r"platform|participant|item|answer|panel|measure|estimat|mode|redesign|non-?respon|administ|simulat|generat|automat|"
    r"writing|paper|based|aware|telescope|catalog|mission|strateg|tool|agent|evidence|creation|scale|statistic|"
    r"application|mapping|operation|field|overview|insight|finding|image|observ|dataset|collection)"
    r"|\b(?:household|national|online|web|user|cross-sectional|opinion|health|social|population|longitudinal|"
    r"questionnaire|developer|practitioner|student|employee|representative|demographic|pilot|field|land|aerial|uav|"
    r"drone|spatial|geophysical|seismic|marine|sky|galaxy|redshift|lensing|radio|photometric|spectroscopic|imaging|"
    r"census|labou?r force|public|attitude|nationwide|international|anonymous|expert|community|industry|industrial|"
    r"global|interview|academic|scientific|automat\w+|synthetic|multi-?country|quantitative|exploratory|crowdsourced|"
    r"visitor|campus|university|ecological|wildlife|underwater|bathymetric|topographic|magnetic|gravity|site|all-sky|"
    r"deep|legacy)\s+surveys?\b(?!\s*(?:of|on)\s+(?:deep|recent|large|the literature|methods|approaches|techniques))"
    r"|\bsurvey(?:\s+study)?\s+(?:of|with|among|from|across|on)\s+(?:[\w.,'&-]+\s+){0,5}?" + PEOPLE +
    r"\b(?!-|\s+(?:model|simulat|interact|interface|behavio|modeling|experience|author|study|intent|privacy|detection))"
    r"|\b(?:from|using|via|through|by|with|in)\s+(?:a|an|the)?\s*(?:[\w-]+\s+){0,3}surveys?\b"
    r"|\bsurvey\s+and\s+(?:interview|field|social media|experiment|focus)"
    r"|\binterviews?\s+and\s+(?:a\s+)?survey", I)

# "review" in the peer-review, code-review, product-review or tool sense
RV_BAD = re.compile(
    r"\breviews\b|peer[- ]?review|code[- ]review|meta-?review|\breview(?:er|ers|ed)\b|\breview-\w"
    r"|(?<!mini)(?<!literature)(?<!scoping)(?<!systematic)\w-review\b"
    r"|\b(?:product|movie|user|customer|app|online|course|hotel|restaurant|book|store|fake|patient|game|design|contract|"
    r"compliance|request|pr|security|safety|legal|document|manuscript|paper|conference|ai|llm|automated|ai-assisted|"
    r"human|group|expert|ethics|ethical|iclr|neurips|judicial|board|clinical|chart|agentic|merge|change|patch|journal|"
    r"self|citation|proposal|grant|teacher|editorial|citizen|regulatory|privacy|visual|academic|scientific)"
    r"\s+review\b(?!\s+of\s+(?:recent|the|methods|approaches|current|advances))"
    r"|\breview\s+(?:generation|generator|comment|process|helpful|text|score|spam|assist|effort|writing|assignment|"
    r"system|agent|agents|automation|screening|bench|benchmark|rating|summar|quality|time|workflow|pipeline|thread|"
    r"fraud|bomb|policy|decision|board|capacity|burden|bottleneck|gate|loop|tool|tools|data|dataset|corpus|and revision|"
    r"sentiment|analysis using|composition|queue|queues|prompt|prompts|update|updates|platform|website)"
    r"|\b(?:automat\w+|generat\w+|writing|screening|conducting|assist\w*|support\w*|accelerat\w+|evaluating|"
    r"benchmark\w*|agents?\s+for|llms?\s+for|models?\s+for|framework\s+for|tool\s+for|streamlin\w+|enhanc\w+|"
    r"using\s+\w+\s+in)\s+(?:[\w,'-]+\s+){0,4}?(?:literature|systematic|scoping|rapid|evidence)\s+"
    r"(?:literature\s+)?review\b", I)

# "overview" of a shared task, a project or an instrument
OV_BAD = re.compile(
    r"\boverviews\b"
    r"|overview\s+(?:of|on)\s+(?:[\w:'.,()&/+-]+\s+){0,14}?(?:track|task|subtasks?|challenge|lab|workshop|competition|"
    r"contest|hackathon|shared tasks?|campaign)\b"
    r"|(?:clef|trec|ntcir|semeval|fire\s+20|dstc|iwslt|bioasq|evalita|iberlef|pan\s+20|\b20[12]\d\b)[^.]*\boverview"
    r"|\boverview[^.]*(?:clef|trec|ntcir|semeval|\bfire\b|dstc|iwslt|bioasq|evalita|iberlef|\bpan\b|\b20[12]\d\b)"
    r"|(?:challenge|project|program|programme|survey|mission|instrument|workshop|competition|track|task|benchmark|"
    r"system|experiment|results?|method|data release|pipeline)s?\W+(?:an?\s+)?overview", I)


def kind(t, prim):
    a = prim.split(".")[0]
    if re.search(r"^\W*position(?:\s+paper)?\W*[:\u2013\u2014-]\s|\bposition paper\b", t, I):
        return "position"
    if a != "astro-ph" and re.search(r"\bsurvey\b", t, I) and not SV_BAD.search(t):
        return "survey"
    if a != "astro-ph" and re.search(
            r"[:\u2013\u2014-]\s*(?:an?|the)?\s*(?:(?:comprehensive|systematic|brief|short|critical|structured|concise|"
            r"unified|literature|recent|technical|state-of-the-art|task-oriented|taxonomy-driven|selective|in-depth|"
            r"holistic|extensive|review|and)[\s,]+){0,4}survey\s*$", t, I):
        return "survey"
    if re.search(r"\breview\b|\bmini-?review\b", t, I) and not RV_BAD.search(t):
        return "review"
    if re.search(
            r"\b(?:systematic|scoping|critical|comprehensive|literature|mini|narrative|integrative|umbrella|rapid|"
            r"multivocal|multi-vocal|state-of-the-art)[- ](?:literature |mapping |scoping )?review\s*"
            r"(?:$|of\b|on\b|and\b|:|,|\.|\()", t, I) and not re.search(
            r"automat|generat|screening|writing|\bagents? for\b|benchmark|LLMs? (?:for|in)\b.*review\s*$", t, I):
        return "review"
    if re.search(r"systematic (?:literature )?mapping|mapping study", t, I):
        return "review"
    if a != "astro-ph" and re.search(r"\boverview\b", t, I) and not OV_BAD.search(t):
        return "overview"
    return None
