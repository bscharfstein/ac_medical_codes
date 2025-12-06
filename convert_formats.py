#!/usr/bin/env python3
# /// script
# requires-python = ">=3.11"
# dependencies = [
#     "pandas>=2.0.0",
#     "openpyxl>=3.1.0",
# ]
# ///
"""Convert the enriched JSON to Excel, Markdown, and Agent KB formats."""

import json
import pandas as pd
from pathlib import Path

# Load the JSON
with open('enriched_codes/dhs_codes_enriched.json', 'r') as f:
    data = json.load(f)

print(f'Loaded {len(data)} codes')

# Helper to convert list items to strings
def to_string_list(items):
    if not items:
        return ''
    result = []
    for item in items:
        if isinstance(item, dict):
            result.append(json.dumps(item))
        else:
            result.append(str(item))
    return '; '.join(result)

# Convert to DataFrame
records = []
for code in data:
    record = dict(code)
    for key in ['common_use_cases', 'example_scenarios', 'related_diagnoses', 'common_modifiers', 'typical_settings']:
        if record.get(key):
            record[key] = to_string_list(record[key])
    records.append(record)

df = pd.DataFrame(records)

# Save Excel
with pd.ExcelWriter('enriched_codes/dhs_codes_enriched.xlsx', engine='openpyxl') as writer:
    df.to_excel(writer, sheet_name='Enriched Codes', index=False)
print('Saved Excel')

# Save Markdown
with open('enriched_codes/dhs_codes_enriched.md', 'w') as f:
    f.write('# DHS Medical Billing Codes - Enriched Reference\n\n')
    f.write('This document contains detailed information about Designated Health Service (DHS) ')
    f.write('medical billing codes, including clinical context, usage examples, and billing considerations.\n\n')
    
    current_cat = None
    for code in sorted(data, key=lambda x: (x.get('category',''), x.get('code',''))):
        if code.get('category') != current_cat:
            current_cat = code.get('category')
            f.write(f'\n---\n\n## {current_cat}\n\n')
        
        f.write(f"### {code.get('code')}: {code.get('short_description')}\n\n")
        
        if code.get('detailed_description'):
            f.write(f"**Description:** {code.get('detailed_description')}\n\n")
        
        if code.get('clinical_context'):
            f.write(f"**Clinical Context:** {code.get('clinical_context')}\n\n")
        
        if code.get('common_use_cases'):
            f.write('**Common Use Cases:**\n')
            for uc in code['common_use_cases']:
                if isinstance(uc, dict):
                    uc = json.dumps(uc)
                f.write(f'- {uc}\n')
            f.write('\n')
        
        if code.get('example_scenarios'):
            f.write('**Example Scenarios:**\n')
            for es in code['example_scenarios']:
                if isinstance(es, dict):
                    es = json.dumps(es)
                f.write(f'- {es}\n')
            f.write('\n')
        
        if code.get('related_diagnoses'):
            diagnoses = [json.dumps(d) if isinstance(d, dict) else str(d) for d in code['related_diagnoses']]
            f.write(f"**Related Diagnoses:** {', '.join(diagnoses)}\n\n")
        
        if code.get('billing_considerations'):
            f.write(f"**Billing Considerations:** {code['billing_considerations']}\n\n")
        
        if code.get('documentation_requirements'):
            f.write(f"**Documentation Requirements:** {code['documentation_requirements']}\n\n")
        
        if code.get('common_modifiers'):
            modifiers = [json.dumps(m) if isinstance(m, dict) else str(m) for m in code['common_modifiers']]
            f.write(f"**Common Modifiers:** {', '.join(modifiers)}\n\n")
        
        if code.get('frequency_limitations'):
            f.write(f"**Frequency Limitations:** {code['frequency_limitations']}\n\n")
        
        if code.get('typical_settings'):
            settings = [json.dumps(s) if isinstance(s, dict) else str(s) for s in code['typical_settings']]
            f.write(f"**Typical Settings:** {', '.join(settings)}\n\n")

print('Saved Markdown')

# Save Agent KB
kb = {
    'metadata': {
        'source': 'DHS Code List Addendum',
        'effective_date': '2026-01-01',
        'total_codes': len(data),
        'categories': list(set(c.get('category','') for c in data)),
        'description': 'Designated Health Service codes under Section 1877 of the Social Security Act (Stark Law)'
    },
    'codes': {c['code']: c for c in data},
    'category_index': {},
    'diagnosis_to_codes': {},
    'setting_to_codes': {},
    'agent_instructions': {
        'code_lookup': "Use the 'codes' dictionary to look up any CPT/HCPCS code directly",
        'category_browse': "Use 'category_index' to find all codes in a specific service category",
        'diagnosis_matching': "Use 'diagnosis_to_codes' to find relevant procedure codes for a given diagnosis",
        'setting_filter': "Use 'setting_to_codes' to filter codes by healthcare setting",
        'billing_tips': "Always check 'billing_considerations' and 'documentation_requirements' before code selection",
        'stark_law_note': "These are Designated Health Services under the Stark Law - physician self-referral rules apply"
    }
}

for code in data:
    cat = code.get('category','')
    if cat not in kb['category_index']:
        kb['category_index'][cat] = []
    kb['category_index'][cat].append(code['code'])
    
    for diag in code.get('related_diagnoses', []):
        d = json.dumps(diag) if isinstance(diag, dict) else str(diag)
        if d not in kb['diagnosis_to_codes']:
            kb['diagnosis_to_codes'][d] = []
        kb['diagnosis_to_codes'][d].append(code['code'])
    
    for setting in code.get('typical_settings', []):
        s = json.dumps(setting) if isinstance(setting, dict) else str(setting)
        if s not in kb['setting_to_codes']:
            kb['setting_to_codes'][s] = []
        kb['setting_to_codes'][s].append(code['code'])

with open('enriched_codes/dhs_codes_agent_kb.json', 'w') as f:
    json.dump(kb, f, indent=2, ensure_ascii=False)
print('Saved Agent KB')

# Print summary
print('\n' + '='*60)
print('CONVERSION COMPLETE')
print('='*60)
print(f'Total codes: {len(data)}')
print('\nCategories:')
for cat in sorted(set(c.get('category','') for c in data)):
    count = len([c for c in data if c.get('category') == cat])
    print(f'  - {cat}: {count} codes')

