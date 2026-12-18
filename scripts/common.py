"""Shared definitions: country groups and the parent-company dictionary applied to all suppliers."""
import re, unicodedata
EU = set('AT BE BG HR CY CZ DK EE FI FR DE EL HU IE IT LV LT LU MT NL PL PT RO SK SI ES SE'.split())
EUROPE = EU | set('NO IS LI CH UK AL BA ME MK RS MD UA TR XK'.split())
# Parent-company dictionary applied to ALL suppliers (multinational IT groups among frequent TED winners).
# Professional-service networks of independently owned national firms (Deloitte, EY, KPMG, PwC, Grant Thornton) keep their
# registered country. Crayon is coded CH from 2 July 2025 (acquisition by SoftwareOne).
PARENT = [
 (r'\bmicrosoft\b','US'), (r'\boracle\b','US'), (r'amazon web services|amazon data services|\baws emea\b','US'), (r'\bgoogle\b','US'),
 (r'\bibm\b|international business machines','US'), (r'\bdxc\b','US'), (r'hewlett[ -]?packard|\bhpe\b','US'), (r'\bdell\b','US'),
 (r'\bcisco\b','US'), (r'\binsight (?:direct|enterprises|technology)','US'), (r'\bsas institute\b','US'), (r'\bebsco\b','US'),
 (r'\besri\b','US'), (r'\bsalesforce\b','US'), (r'\bservicenow\b','US'), (r'\bvmware\b','US'), (r'\bkyndryl\b','US'),
 (r'\baccenture\b','IE'), (r'software\s?one|\bcomparex\b','CH'), (r'\bswisscom\b','CH'),
 (r'\bcrayon\b','NO'), (r'\batea\b','NO'), (r'\bvisma\b','NO'),
 (r'\bbechtle\b','DE'), (r'\bt-?systems\b|deutsche telekom|telekom deutschland|\bt-?mobile\b','DE'), (r'\bsap\b','DE'),
 (r'\bcancom\b','DE'), (r'\bsiemens\b','DE'), (r'compugroup','DE'),
 (r'sopra steria','FR'), (r'\batos\b','FR'), (r'\binetum\b|\bgfi\b','FR'), (r'\bcapgemini\b','FR'), (r'\borange\b','FR'),
 (r'\balten\b','FR'), (r'\bspie\b','FR'), (r'berger[ -]?levrault','FR'), (r'\baxians\b','FR'),
 (r'\bindra\b','ES'), (r'telef[oó]nica','ES'), (r'\bseidor\b','ES'),
 (r'\bfujitsu\b','JP'), (r'ntt data|\beveris\b|dimension data','JP'), (r'konica minolta','JP'),
 (r'\bcgi\b','CA'), (r'\basseco\b','PL'), (r'computacenter','UK'), (r'\bscc\b|specialist computer centres','UK'),
 (r'\bvodafone\b','UK'), (r'\bclaranet\b','UK'), (r'\bhays\b','UK'), (r'\belsevier\b','UK'),
 (r'\btelia\b','SE'), (r'\btieto','FI'), (r'\bnetcompany\b','DK'), (r'wolters kluwer','NL'), (r'\bbearingpoint\b','NL'),
 (r'\beconocom\b','BE'), (r'telecom italia|\btim\b','IT'), (r'\bdedalus\b','IT'), (r'\bkmd\b','JP'),
]

LEGAL = r'\b(gmbh|ag|sa|s\.a|sas|sarl|srl|s\.r\.l|spa|s\.p\.a|bv|b\.v|nv|n\.v|ltd|limited|plc|inc|llc|oy|oyj|ab|as|a/s|aps|sp z o o|sp\. z o\.o|kft|zrt|d\.o\.o|doo|s\.l|sl|sro|s\.r\.o|ooo|ae|a\.e|ike|epe|o\.e|oe|ltda|kg|co|corp|corporation|company|group|holding|α\.?ε\.?|ε\.?π\.?ε\.?|ι\.?κ\.?ε\.?|ο\.?ε\.?|μ\.?α\.?ε\.?)(?=\W|$)'
def supplier_entity(name):
    """Entity key: parent group label if in the dictionary, else a Unicode-preserving normalised name."""
    if not isinstance(name, str): return ''
    low = name.lower()
    for p, c in PARENT:
        if re.search(p, low): return 'G:' + p
    s = unicodedata.normalize('NFKC', name).casefold()
    s = re.sub(LEGAL, ' ', s)
    return 'N:' + re.sub(r'[\W_]+', '', s)[:60]
