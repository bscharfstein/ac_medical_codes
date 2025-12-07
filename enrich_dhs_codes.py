#!/usr/bin/env python3
# /// script
# requires-python = ">=3.11"
# dependencies = [
#     "openai>=1.0.0",
#     "pandas>=2.0.0",
#     "openpyxl>=3.1.0",
#     "tqdm>=4.65.0",
# ]
# ///
"""
DHS Code Enrichment Script

This script reads DHS (Designated Health Service) code list addendums containing
CPT/HCPCS medical billing codes and uses OpenAI to generate comprehensive descriptions
including usage scenarios, clinical examples, and billing-relevant information.

Usage:
    python enrich_dhs_codes.py [--input FILE] [--output FILE] [--batch-size N] [--limit N]

Requirements:
    pip install openai pandas openpyxl tqdm
    
Environment:
    OPENAI_API_KEY must be set
"""

import os
import re
import json
import argparse
import logging
from pathlib import Path
from typing import Optional
from dataclasses import dataclass, asdict
from concurrent.futures import ThreadPoolExecutor, as_completed

import pandas as pd
from openai import OpenAI
from tqdm import tqdm

# Configure logging
logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(levelname)s - %(message)s'
)
logger = logging.getLogger(__name__)


@dataclass
class EnrichedCode:
    """Represents an enriched medical billing code with detailed information."""
    code: str
    short_description: str
    category: str
    
    # AI-generated enrichments
    detailed_description: str = ""
    clinical_context: str = ""
    common_use_cases: list[str] = None
    example_scenarios: list[str] = None
    related_diagnoses: list[str] = None
    billing_considerations: str = ""
    documentation_requirements: str = ""
    common_modifiers: list[str] = None
    frequency_limitations: str = ""
    typical_settings: list[str] = None
    
    def __post_init__(self):
        if self.common_use_cases is None:
            self.common_use_cases = []
        if self.example_scenarios is None:
            self.example_scenarios = []
        if self.related_diagnoses is None:
            self.related_diagnoses = []
        if self.common_modifiers is None:
            self.common_modifiers = []
        if self.typical_settings is None:
            self.typical_settings = []


class DHSCodeParser:
    """Parses DHS code list addendum files."""
    
    # Category patterns to identify sections
    CATEGORY_PATTERNS = [
        (r"CLINICAL LABORATORY SERVICES", "Clinical Laboratory Services"),
        (r"PHYSICAL THERAPY.*OCCUPATIONAL THERAPY.*SPEECH", "Physical/Occupational Therapy & Speech-Language Pathology"),
        (r"RADIOLOGY AND CERTAIN OTHER IMAGING", "Radiology and Imaging Services"),
        (r"RADIATION THERAPY SERVICES", "Radiation Therapy Services"),
        (r"EPO AND OTHER DIALYSIS", "EPO and Dialysis-Related Drugs"),
        (r"PREVENTIVE SCREENING TESTS AND VACCINES", "Preventive Screening and Vaccines"),
    ]
    
    # Pattern to match code lines: CODE<tab>Description
    CODE_PATTERN = re.compile(r'^([A-Z0-9]{4,7})\s+(.+?)(?:\s*\t|$)')
    
    def __init__(self, file_path: str):
        self.file_path = Path(file_path)
        
    def parse(self) -> list[dict]:
        """Parse the DHS code file and return a list of code entries."""
        codes = []
        current_category = "Unknown"
        
        with open(self.file_path, 'r', encoding='utf-8', errors='ignore') as f:
            for line in f:
                line = line.strip()
                
                # Check for category changes
                for pattern, category_name in self.CATEGORY_PATTERNS:
                    if re.search(pattern, line, re.IGNORECASE):
                        current_category = category_name
                        logger.info(f"Entering category: {current_category}")
                        break
                
                # Try to match a code line
                match = self.CODE_PATTERN.match(line)
                if match:
                    code = match.group(1).strip()
                    description = match.group(2).strip()
                    
                    # Clean up description - remove trailing tabs and extra whitespace
                    description = re.sub(r'\t+', ' ', description).strip()
                    description = re.sub(r'\s+', ' ', description)
                    
                    # Skip header-like entries
                    if description and not description.startswith('"INCLUDE') and not description.startswith('INCLUDE'):
                        codes.append({
                            'code': code,
                            'short_description': description,
                            'category': current_category
                        })
        
        logger.info(f"Parsed {len(codes)} codes from file")
        return codes


class OpenAIEnricher:
    """Uses OpenAI to generate detailed descriptions for medical codes."""
    
    SYSTEM_PROMPT = """You are a medical coding and billing expert with deep knowledge of CPT, HCPCS, 
and ICD-10 coding systems. Your role is to provide comprehensive, accurate information about medical 
billing codes that would be useful for healthcare billing professionals and medical billing AI agents.

When providing information about a code:
1. Be accurate and precise - these codes are used for real medical billing
2. Provide practical, actionable information
3. Include specific examples that illustrate when the code would be used
4. Consider compliance and documentation requirements
5. Note any common billing pitfalls or considerations

Respond ONLY with valid JSON matching the requested schema. Do not include any text outside the JSON."""

    CODE_ENRICHMENT_PROMPT = """Analyze this medical billing code and provide detailed information:

Code: {code}
Short Description: {short_description}
Category: {category}

Provide a comprehensive analysis in the following JSON format:
{{
    "detailed_description": "A thorough 2-3 sentence description of what this code represents, including the specific medical service, procedure, or test it covers",
    "clinical_context": "Explanation of the clinical/medical context - why this service is performed, what conditions it addresses, and its role in patient care",
    "common_use_cases": ["List of 3-5 common scenarios when this code would be billed"],
    "example_scenarios": ["2-3 specific clinical examples with brief patient presentations that would warrant this code"],
    "related_diagnoses": ["3-5 ICD-10 diagnosis codes or conditions commonly associated with this service"],
    "billing_considerations": "Important billing notes including any bundling rules, payer-specific considerations, or common denial reasons",
    "documentation_requirements": "Key documentation elements that must be present in the medical record to support this code",
    "common_modifiers": ["List any commonly used modifiers with this code (e.g., 26, TC, 59) and when they apply"],
    "frequency_limitations": "Any Medicare/payer frequency limits or medical necessity requirements",
    "typical_settings": ["Healthcare settings where this service is typically performed (e.g., hospital outpatient, physician office, ASC)"]
}}

Respond with ONLY the JSON object, no additional text."""

    def __init__(self, api_key: Optional[str] = None, model: str = "gpt-4o-mini"):
        self.client = OpenAI(api_key=api_key or os.environ.get("OPENAI_API_KEY"))
        self.model = model
        
    def enrich_code(self, code_data: dict) -> EnrichedCode:
        """Enrich a single code with AI-generated detailed information."""
        prompt = self.CODE_ENRICHMENT_PROMPT.format(
            code=code_data['code'],
            short_description=code_data['short_description'],
            category=code_data['category']
        )
        
        try:
            response = self.client.chat.completions.create(
                model=self.model,
                messages=[
                    {"role": "system", "content": self.SYSTEM_PROMPT},
                    {"role": "user", "content": prompt}
                ],
            )
            
            content = response.choices[0].message.content.strip()
            
            # Clean up potential markdown code blocks
            if content.startswith("```"):
                content = re.sub(r'^```(?:json)?\n?', '', content)
                content = re.sub(r'\n?```$', '', content)
            
            enrichment = json.loads(content)
            
            return EnrichedCode(
                code=code_data['code'],
                short_description=code_data['short_description'],
                category=code_data['category'],
                detailed_description=enrichment.get('detailed_description', ''),
                clinical_context=enrichment.get('clinical_context', ''),
                common_use_cases=enrichment.get('common_use_cases', []),
                example_scenarios=enrichment.get('example_scenarios', []),
                related_diagnoses=enrichment.get('related_diagnoses', []),
                billing_considerations=enrichment.get('billing_considerations', ''),
                documentation_requirements=enrichment.get('documentation_requirements', ''),
                common_modifiers=enrichment.get('common_modifiers', []),
                frequency_limitations=enrichment.get('frequency_limitations', ''),
                typical_settings=enrichment.get('typical_settings', [])
            )
            
        except json.JSONDecodeError as e:
            logger.error(f"JSON parse error for code {code_data['code']}: {e}")
            return EnrichedCode(
                code=code_data['code'],
                short_description=code_data['short_description'],
                category=code_data['category'],
                detailed_description=f"Error parsing AI response: {str(e)}"
            )
        except Exception as e:
            logger.error(f"Error enriching code {code_data['code']}: {e}")
            return EnrichedCode(
                code=code_data['code'],
                short_description=code_data['short_description'],
                category=code_data['category'],
                detailed_description=f"Error: {str(e)}"
            )
    
    def enrich_batch(self, codes: list[dict], max_workers: int = 5, 
                     progress_callback=None) -> list[EnrichedCode]:
        """Enrich multiple codes in parallel."""
        enriched = []
        
        with ThreadPoolExecutor(max_workers=max_workers) as executor:
            future_to_code = {
                executor.submit(self.enrich_code, code): code 
                for code in codes
            }
            
            for future in tqdm(as_completed(future_to_code), total=len(codes), 
                              desc="Enriching codes"):
                try:
                    result = future.result()
                    enriched.append(result)
                    if progress_callback:
                        progress_callback(result)
                except Exception as e:
                    code = future_to_code[future]
                    logger.error(f"Failed to enrich {code['code']}: {e}")
                    enriched.append(EnrichedCode(
                        code=code['code'],
                        short_description=code['short_description'],
                        category=code['category'],
                        detailed_description=f"Failed to enrich: {str(e)}"
                    ))
        
        return enriched


class OutputFormatter:
    """Formats enriched codes for various output formats."""
    
    @staticmethod
    def to_dataframe(enriched_codes: list[EnrichedCode]) -> pd.DataFrame:
        """Convert enriched codes to a pandas DataFrame."""
        records = []
        for code in enriched_codes:
            record = asdict(code)
            # Convert lists to semicolon-separated strings for Excel compatibility
            for key in ['common_use_cases', 'example_scenarios', 'related_diagnoses', 
                       'common_modifiers', 'typical_settings']:
                if record.get(key):
                    record[key] = '; '.join(record[key])
            records.append(record)
        return pd.DataFrame(records)
    
    @staticmethod
    def to_json(enriched_codes: list[EnrichedCode], output_path: str):
        """Save enriched codes as JSON."""
        data = [asdict(code) for code in enriched_codes]
        with open(output_path, 'w', encoding='utf-8') as f:
            json.dump(data, f, indent=2, ensure_ascii=False)
        logger.info(f"Saved {len(enriched_codes)} codes to {output_path}")
    
    @staticmethod
    def to_excel(enriched_codes: list[EnrichedCode], output_path: str):
        """Save enriched codes as Excel with formatting."""
        df = OutputFormatter.to_dataframe(enriched_codes)
        
        with pd.ExcelWriter(output_path, engine='openpyxl') as writer:
            df.to_excel(writer, sheet_name='Enriched Codes', index=False)
            
            # Auto-adjust column widths
            worksheet = writer.sheets['Enriched Codes']
            for idx, col in enumerate(df.columns):
                max_length = max(
                    df[col].astype(str).apply(len).max(),
                    len(col)
                )
                # Cap at 60 characters for readability
                adjusted_width = min(max_length + 2, 60)
                worksheet.column_dimensions[chr(65 + idx)].width = adjusted_width
        
        logger.info(f"Saved {len(enriched_codes)} codes to {output_path}")
    
    @staticmethod
    def to_markdown(enriched_codes: list[EnrichedCode], output_path: str):
        """Save enriched codes as a Markdown document for easy reading."""
        with open(output_path, 'w', encoding='utf-8') as f:
            f.write("# DHS Medical Billing Codes - Enriched Reference\n\n")
            f.write("This document contains detailed information about Designated Health Service (DHS) ")
            f.write("medical billing codes, including clinical context, usage examples, and billing considerations.\n\n")
            
            current_category = None
            for code in sorted(enriched_codes, key=lambda x: (x.category, x.code)):
                if code.category != current_category:
                    current_category = code.category
                    f.write(f"\n---\n\n## {current_category}\n\n")
                
                f.write(f"### {code.code}: {code.short_description}\n\n")
                
                if code.detailed_description:
                    f.write(f"**Description:** {code.detailed_description}\n\n")
                
                if code.clinical_context:
                    f.write(f"**Clinical Context:** {code.clinical_context}\n\n")
                
                if code.common_use_cases:
                    f.write("**Common Use Cases:**\n")
                    for use_case in code.common_use_cases:
                        f.write(f"- {use_case}\n")
                    f.write("\n")
                
                if code.example_scenarios:
                    f.write("**Example Scenarios:**\n")
                    for scenario in code.example_scenarios:
                        f.write(f"- {scenario}\n")
                    f.write("\n")
                
                if code.related_diagnoses:
                    f.write(f"**Related Diagnoses:** {', '.join(code.related_diagnoses)}\n\n")
                
                if code.billing_considerations:
                    f.write(f"**Billing Considerations:** {code.billing_considerations}\n\n")
                
                if code.documentation_requirements:
                    f.write(f"**Documentation Requirements:** {code.documentation_requirements}\n\n")
                
                if code.common_modifiers:
                    f.write(f"**Common Modifiers:** {', '.join(code.common_modifiers)}\n\n")
                
                if code.frequency_limitations:
                    f.write(f"**Frequency Limitations:** {code.frequency_limitations}\n\n")
                
                if code.typical_settings:
                    f.write(f"**Typical Settings:** {', '.join(code.typical_settings)}\n\n")
        
        logger.info(f"Saved {len(enriched_codes)} codes to {output_path}")


def create_agent_knowledge_base(enriched_codes: list[EnrichedCode], output_path: str):
    """
    Create a structured knowledge base optimized for AI agent consumption.
    
    This format is designed for RAG (Retrieval Augmented Generation) systems
    and medical billing AI agents.
    """
    knowledge_base = {
        "metadata": {
            "source": "DHS Code List Addendum",
            "effective_date": "2026-01-01",
            "total_codes": len(enriched_codes),
            "categories": list(set(c.category for c in enriched_codes)),
            "description": "Designated Health Service codes under Section 1877 of the Social Security Act (Stark Law)"
        },
        "codes": {},
        "category_index": {},
        "diagnosis_to_codes": {},
        "setting_to_codes": {}
    }
    
    # Build main code index and reverse indices
    for code in enriched_codes:
        code_dict = asdict(code)
        knowledge_base["codes"][code.code] = code_dict
        
        # Category index
        if code.category not in knowledge_base["category_index"]:
            knowledge_base["category_index"][code.category] = []
        knowledge_base["category_index"][code.category].append(code.code)
        
        # Diagnosis reverse index
        for diagnosis in code.related_diagnoses:
            if diagnosis not in knowledge_base["diagnosis_to_codes"]:
                knowledge_base["diagnosis_to_codes"][diagnosis] = []
            knowledge_base["diagnosis_to_codes"][diagnosis].append(code.code)
        
        # Setting reverse index
        for setting in code.typical_settings:
            if setting not in knowledge_base["setting_to_codes"]:
                knowledge_base["setting_to_codes"][setting] = []
            knowledge_base["setting_to_codes"][setting].append(code.code)
    
    # Add helper text for agents
    knowledge_base["agent_instructions"] = {
        "code_lookup": "Use the 'codes' dictionary to look up any CPT/HCPCS code directly",
        "category_browse": "Use 'category_index' to find all codes in a specific service category",
        "diagnosis_matching": "Use 'diagnosis_to_codes' to find relevant procedure codes for a given diagnosis",
        "setting_filter": "Use 'setting_to_codes' to filter codes by healthcare setting",
        "billing_tips": "Always check 'billing_considerations' and 'documentation_requirements' before code selection",
        "stark_law_note": "These are Designated Health Services under the Stark Law - physician self-referral rules apply"
    }
    
    with open(output_path, 'w', encoding='utf-8') as f:
        json.dump(knowledge_base, f, indent=2, ensure_ascii=False)
    
    logger.info(f"Created agent knowledge base at {output_path}")
    return knowledge_base


def main():
    parser = argparse.ArgumentParser(
        description="Enrich DHS medical billing codes with detailed AI-generated descriptions"
    )
    parser.add_argument(
        "--input", "-i",
        default="2026_dhs_code_list_addendum_12_01_2025/2026_DHS_Code_List_Addendum_12_01_2025.txt",
        help="Path to the DHS code list file"
    )
    parser.add_argument(
        "--output-dir", "-o",
        default="enriched_codes",
        help="Output directory for generated files"
    )
    parser.add_argument(
        "--limit", "-l",
        type=int,
        default=None,
        help="Limit number of codes to process (useful for testing)"
    )
    parser.add_argument(
        "--batch-size", "-b",
        type=int,
        default=30,
        help="Number of parallel API requests"
    )
    parser.add_argument(
        "--model", "-m",
        default="gpt-4o-mini",
        help="OpenAI model to use (default: gpt-5-mini)"
    )
    parser.add_argument(
        "--categories",
        nargs="+",
        help="Only process specific categories (partial match)"
    )
    parser.add_argument(
        "--resume",
        help="Path to existing JSON output to resume from"
    )
    
    args = parser.parse_args()
    
    # Validate API key
    if not os.environ.get("OPENAI_API_KEY"):
        logger.error("OPENAI_API_KEY environment variable not set")
        print("\nPlease set your OpenAI API key:")
        print("  export OPENAI_API_KEY='your-api-key-here'")
        return 1
    
    # Create output directory
    output_dir = Path(args.output_dir)
    output_dir.mkdir(exist_ok=True)
    
    # Parse codes
    logger.info(f"Parsing codes from {args.input}")
    parser_obj = DHSCodeParser(args.input)
    codes = parser_obj.parse()
    
    # Filter by categories if specified
    if args.categories:
        codes = [
            c for c in codes 
            if any(cat.lower() in c['category'].lower() for cat in args.categories)
        ]
        logger.info(f"Filtered to {len(codes)} codes in specified categories")
    
    # Load existing progress if resuming
    existing_codes = set()
    enriched_results = []
    if args.resume and Path(args.resume).exists():
        logger.info(f"Resuming from {args.resume}")
        with open(args.resume, 'r') as f:
            existing_data = json.load(f)
        for item in existing_data:
            enriched_results.append(EnrichedCode(**item))
            existing_codes.add(item['code'])
        codes = [c for c in codes if c['code'] not in existing_codes]
        logger.info(f"Loaded {len(existing_codes)} existing codes, {len(codes)} remaining")
    
    # Apply limit
    if args.limit:
        codes = codes[:args.limit]
        logger.info(f"Limited to {len(codes)} codes")
    
    if not codes:
        logger.info("No codes to process")
        if enriched_results:
            # Just save the existing results
            pass
        else:
            return 0
    
    # Enrich codes
    if codes:
        logger.info(f"Enriching {len(codes)} codes using {args.model}...")
        enricher = OpenAIEnricher(model=args.model)
        new_results = enricher.enrich_batch(codes, max_workers=args.batch_size)
        enriched_results.extend(new_results)
    
    # Sort by category and code
    enriched_results.sort(key=lambda x: (x.category, x.code))
    
    # Generate outputs
    logger.info("Generating output files...")
    
    # JSON (primary format for programmatic use)
    OutputFormatter.to_json(
        enriched_results, 
        output_dir / "dhs_codes_enriched.json"
    )
    
    # Excel (for human review and editing)
    OutputFormatter.to_excel(
        enriched_results,
        output_dir / "dhs_codes_enriched.xlsx"
    )
    
    # Markdown (for documentation)
    OutputFormatter.to_markdown(
        enriched_results,
        output_dir / "dhs_codes_enriched.md"
    )
    
    # Agent knowledge base (optimized for AI consumption)
    create_agent_knowledge_base(
        enriched_results,
        output_dir / "dhs_codes_agent_kb.json"
    )
    
    # Summary
    print("\n" + "="*60)
    print("ENRICHMENT COMPLETE")
    print("="*60)
    print(f"Total codes processed: {len(enriched_results)}")
    print(f"\nOutput files created in '{output_dir}/':")
    print(f"  - dhs_codes_enriched.json    (Full structured data)")
    print(f"  - dhs_codes_enriched.xlsx    (Excel spreadsheet)")
    print(f"  - dhs_codes_enriched.md      (Markdown documentation)")
    print(f"  - dhs_codes_agent_kb.json    (AI agent knowledge base)")
    print("\nCategories processed:")
    for cat in sorted(set(c.category for c in enriched_results)):
        count = len([c for c in enriched_results if c.category == cat])
        print(f"  - {cat}: {count} codes")
    
    return 0


if __name__ == "__main__":
    exit(main())

