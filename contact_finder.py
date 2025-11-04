
import sqlite3
import json
import os
import time
import logging
import re
from datetime import datetime
from typing import Optional, Dict, List
from tavily import TavilyClient
import openai
from dotenv import load_dotenv

# Load environment variables from .env file
load_dotenv()

# Configure logging
logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(levelname)s - %(message)s',
    handlers=[
        logging.FileHandler('contact_finder.log', encoding='utf-8'),
        logging.StreamHandler()
    ]
)
logger = logging.getLogger(__name__)


class ContactCache:
    """Cache for storing supplier contact information"""
    
    def __init__(self, db_path: str = "contact_cache.db"):
        self.db_path = db_path
        self._init_db()
    
    def _init_db(self):
        """Initialize database with contacts table"""
        conn = sqlite3.connect(self.db_path)
        cursor = conn.cursor()
        cursor.execute("""
            CREATE TABLE IF NOT EXISTS contacts (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                company_name TEXT UNIQUE NOT NULL,
                company_name_normalized TEXT NOT NULL,
                phone TEXT,
                email TEXT,
                address TEXT,
                website TEXT,
                country TEXT,
                additional_info TEXT,
                confidence TEXT,
                source TEXT,
                last_updated TIMESTAMP DEFAULT CURRENT_TIMESTAMP
            )
        """)
        
        # Create index for faster lookups
        cursor.execute("""
            CREATE INDEX IF NOT EXISTS idx_normalized_name 
            ON contacts(company_name_normalized)
        """)
        
        conn.commit()
        conn.close()
        logger.info(f"Database initialized: {self.db_path}")
    
    def normalize_company_name(self, company_name: str) -> str:
        """Normalize company name for matching (lowercase, remove special chars)"""
        if not company_name:
            return ""
        normalized = company_name.lower()
        normalized = re.sub(r'[^\w\s]', '', normalized)  # Remove special chars
        normalized = re.sub(r'\s+', ' ', normalized).strip()  # Normalize spaces
        return normalized
    
    def get_contact(self, company_name: str) -> Optional[Dict]:
        """Get contact info from cache"""
        normalized = self.normalize_company_name(company_name)
        
        if not normalized:
            return None
        
        conn = sqlite3.connect(self.db_path)
        conn.row_factory = sqlite3.Row
        cursor = conn.cursor()
        
        cursor.execute("""
            SELECT * FROM contacts 
            WHERE company_name_normalized = ?
        """, (normalized,))
        
        row = cursor.fetchone()
        conn.close()
        
        if row:
            result = dict(row)
            # Parse additional_info JSON
            if result.get('additional_info'):
                try:
                    result['additional_info'] = json.loads(result['additional_info'])
                except:
                    result['additional_info'] = {}
            return result
        return None
    
    def save_contact(self, company_name: str, contact_info: Dict) -> None:
        """Save contact info to cache"""
        normalized = self.normalize_company_name(company_name)
        
        if not normalized:
            logger.warning(f"Cannot save contact with empty normalized name: {company_name}")
            return
        
        conn = sqlite3.connect(self.db_path)
        cursor = conn.cursor()
        
        cursor.execute("""
            INSERT OR REPLACE INTO contacts 
            (company_name, company_name_normalized, phone, email, address, 
             website, country, additional_info, confidence, source, last_updated)
            VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
        """, (
            company_name,
            normalized,
            contact_info.get('phone'),
            contact_info.get('email'),
            contact_info.get('address'),
            contact_info.get('website'),
            contact_info.get('country'),
            json.dumps(contact_info.get('additional_info', {})),
            contact_info.get('confidence'),
            contact_info.get('source', 'unknown'),
            datetime.now()
        ))
        
        conn.commit()
        conn.close()
        logger.info(f"Saved to cache: {company_name}")
    
    def get_all_cached_companies(self) -> List[str]:
        """Get list of all cached company names"""
        conn = sqlite3.connect(self.db_path)
        cursor = conn.cursor()
        cursor.execute("SELECT company_name FROM contacts ORDER BY company_name")
        companies = [row[0] for row in cursor.fetchall()]
        conn.close()
        return companies
    
    def get_cache_stats(self) -> Dict:
        """Get cache statistics"""
        conn = sqlite3.connect(self.db_path)
        cursor = conn.cursor()
        
        cursor.execute("SELECT COUNT(*) FROM contacts")
        total = cursor.fetchone()[0]
        
        cursor.execute("SELECT COUNT(*) FROM contacts WHERE phone IS NOT NULL")
        with_phone = cursor.fetchone()[0]
        
        cursor.execute("SELECT COUNT(*) FROM contacts WHERE email IS NOT NULL")
        with_email = cursor.fetchone()[0]
        
        conn.close()
        
        return {
            'total_cached': total,
            'with_phone': with_phone,
            'with_email': with_email
        }


class TavilySearcher:
    """Search for company contact information using Tavily API"""
    
    def __init__(self, api_key: str = None):
        self.api_key = api_key or os.getenv("TAVILY_API_KEY")
        if not self.api_key:
            raise ValueError("Tavily API key required. Set TAVILY_API_KEY environment variable or pass as parameter.")
        self.client = TavilyClient(api_key=self.api_key)
    
    def search_company_contact(self, company_name: str, country: str = None) -> Optional[Dict]:
        """Search for company contact information"""
        # Build search query
        query = f"{company_name} contact information"
        if country and country != 'N/A':
            query += f" {country}"
        
        logger.info(f"🔍 Tavily search: {query}")
        
        try:
            # Tavily search with specific parameters
            results = self.client.search(
                query=query,
                search_depth="advanced",  # More thorough search
                max_results=5,  # Get top 5 results
                include_answer=False,  # Don't need Tavily's answer, we'll use GPT
                exclude_domains=["facebook.com", "twitter.com", "instagram.com", "linkedin.com"]  # Skip social media
            )
            
            logger.info(f"✓ Tavily found {len(results.get('results', []))} results")
            return results
            
        except Exception as e:
            logger.error(f"Tavily search failed: {e}")
            return None


class ContactExtractor:
    """Extract structured contact info from search results using OpenAI"""
    
    def __init__(self, api_key: str = None, model: str = "gpt-4o-mini"):
        self.api_key = api_key or os.getenv("OPENAI_API_KEY")
        if not self.api_key:
            raise ValueError("OpenAI API key required. Set OPENAI_API_KEY environment variable or pass as parameter.")
        openai.api_key = self.api_key
        self.model = model
        logger.info(f"Using OpenAI model: {self.model}")
    
    def extract_contact_info(self, company_name: str, search_results: Dict) -> Optional[Dict]:
        """Extract contact info from Tavily search results using GPT"""
        
        if not search_results or not search_results.get('results'):
            logger.warning("No search results to extract from")
            return None
        
        # Prepare search results context for GPT
        context = self._format_search_results(search_results)
        
        # Create prompt for GPT
        prompt = f"""You are a contact information extraction expert. 

I searched for contact information about the company "{company_name}" and got the following search results:

{context}

Please extract and return the contact information in the following JSON format:
{{
    "phone": "phone number if found, otherwise null",
    "email": "email address if found, otherwise null",
    "address": "full physical address if found, otherwise null",
    "website": "official website URL if found, otherwise null",
    "country": "country if found, otherwise null",
    "additional_info": {{
        "registration_number": "company registration number if found",
        "tax_number": "tax/VAT number if found",
        "fax": "fax number if found",
        "mobile": "mobile number if found (separate from main phone)"
    }},
    "confidence": "high/medium/low based on how reliable the sources are"
}}

Rules:
1. Only include information you're confident about from the search results
2. Use null for fields you cannot find (do not use "N/A" or empty strings)
3. Format phone numbers in international format if possible (e.g., +36 78 421 895)
4. Verify the information seems legitimate (not spam/fake)
5. If multiple sources contradict, use the most reliable source
6. Prefer official company websites over directories
7. Return ONLY valid JSON, no additional text or explanation

JSON Response:"""

        try:
            logger.info(f"🤖 OpenAI extracting contact info...")
            
            response = openai.chat.completions.create(
                model=self.model,
                messages=[
                    {"role": "system", "content": "You are a precise data extraction assistant. Always return valid JSON with null for missing values."},
                    {"role": "user", "content": prompt}
                ],
                temperature=0.1,  # Low temperature for consistent extraction
                response_format={"type": "json_object"}  # Force JSON response
            )
            
            result = response.choices[0].message.content
            contact_info = json.loads(result)
            
            logger.info(f"✓ OpenAI extracted contact info (confidence: {contact_info.get('confidence', 'unknown')})")
            return contact_info
            
        except json.JSONDecodeError as e:
            logger.error(f"Failed to parse OpenAI JSON response: {e}")
            return None
        except Exception as e:
            logger.error(f"OpenAI extraction failed: {e}")
            return None
    
    def _format_search_results(self, search_results: Dict) -> str:
        """Format Tavily search results for GPT prompt"""
        if not search_results or 'results' not in search_results:
            return "No search results available"
        
        formatted = []
        for idx, result in enumerate(search_results['results'][:5], 1):  # Limit to 5 results
            formatted.append(f"""
Source {idx}:
Title: {result.get('title', 'N/A')}
URL: {result.get('url', 'N/A')}
Content: {result.get('content', 'N/A')[:500]}...
---
""")
        
        return "\n".join(formatted)


class ContactFinder:
    """Main system to find supplier contact information"""
    
    def __init__(self, tavily_api_key: str = None, openai_api_key: str = None, openai_model: str = "gpt-4o-mini", auto_export: bool = False):

        logger.info("Initializing Contact Finder...")
        self.cache = ContactCache()
        self.searcher = TavilySearcher(api_key=tavily_api_key)
        self.extractor = ContactExtractor(api_key=openai_api_key, model=openai_model)
        self.auto_export = auto_export  # Auto-export each search to JSON
        self.export_dir = "exported_contacts"  # Directory for exported JSON files
        
        # Create export directory if auto_export is enabled
        if self.auto_export and not os.path.exists(self.export_dir):
            os.makedirs(self.export_dir)
            logger.info(f"Created export directory: {self.export_dir}")
        
        logger.info("✓ Contact Finder initialized")
        if self.auto_export:
            logger.info(f"📤 Auto-export enabled -> {self.export_dir}/")
    
    def get_contact_info(self, company_name: str, country: str = None, force_refresh: bool = False) -> Optional[Dict]:

        if not company_name or company_name == 'N/A':
            logger.warning("Invalid company name provided")
            return None
        
        logger.info(f"\n{'='*60}")
        logger.info(f"Getting contact info for: {company_name}")
        logger.info(f"{'='*60}")
        
        # Check cache first (unless force refresh)
        if not force_refresh:
            cached = self.cache.get_contact(company_name)
            if cached:
                logger.info(f"✓ Found in cache: {company_name}")
                logger.info(f"  Last updated: {cached.get('last_updated', 'unknown')}")
                return cached
        
        logger.info(f"Not in cache. Searching online for: {company_name}")
        
        # Search using Tavily
        search_results = self.searcher.search_company_contact(company_name, country)
        
        if not search_results:
            logger.warning(f"No search results found for: {company_name}")
            return None
        
        # Extract contact info using OpenAI
        contact_info = self.extractor.extract_contact_info(company_name, search_results)
        
        if not contact_info:
            logger.warning(f"Failed to extract contact info for: {company_name}")
            return None
        
        # Add metadata
        contact_info['source'] = 'tavily_openai'
        contact_info['company_name'] = company_name
        if country and country != 'N/A':
            contact_info['country'] = country
        
        # Save to cache
        self.cache.save_contact(company_name, contact_info)
        
        # Auto-export if enabled
        if self.auto_export:
            self.export_contact_to_json(company_name, contact_info)
        
        return contact_info
    
    def get_contacts_from_json(self, json_file: str, company_field: str = "company_name", 
                               country_field: str = "country", limit: int = None) -> Dict[str, Dict]:

        logger.info(f"\n{'='*60}")
        logger.info(f"Processing JSON file: {json_file}")
        logger.info(f"{'='*60}")
        
        # Load JSON
        try:
            with open(json_file, 'r', encoding='utf-8') as f:
                data = json.load(f)
        except Exception as e:
            logger.error(f"Failed to load JSON file: {e}")
            return {}
        
        # Extract unique companies
        if 'products' in data:  # FreshDi format
            suppliers = data['products']
        elif isinstance(data, list):  # Direct list format
            suppliers = data
        else:  # Unknown format
            suppliers = [data]
        
        unique_companies = {}
        for supplier in suppliers:
            company = supplier.get(company_field)
            country = supplier.get(country_field)
            if company and company != 'N/A':
                if company not in unique_companies:
                    unique_companies[company] = country
        
        logger.info(f"Found {len(unique_companies)} unique companies in JSON")
        
        # Get cached companies
        cached_companies = set(
            self.cache.normalize_company_name(c) 
            for c in self.cache.get_all_cached_companies()
        )
        
        # Filter to only companies not in cache
        to_search = {
            company: country 
            for company, country in unique_companies.items()
            if self.cache.normalize_company_name(company) not in cached_companies
        }
        
        already_cached = len(unique_companies) - len(to_search)
        logger.info(f"✓ {already_cached} companies already cached")
        logger.info(f"🔍 {len(to_search)} companies need searching")
        
        # Apply limit if specified
        if limit and len(to_search) > limit:
            logger.info(f"⚠️  Limiting to {limit} new searches")
            to_search = dict(list(to_search.items())[:limit])
        
        # Search for each company
        results = {}
        successful = 0
        failed = 0
        
        for idx, (company, country) in enumerate(to_search.items(), 1):
            logger.info(f"\n[{idx}/{len(to_search)}] Processing: {company}")
            
            try:
                contact_info = self.get_contact_info(company, country)
                if contact_info:
                    results[company] = contact_info
                    successful += 1
                else:
                    failed += 1
            except Exception as e:
                logger.error(f"Error processing {company}: {e}")
                failed += 1
            
            # Rate limiting (be nice to APIs)
            if idx < len(to_search):
                logger.info("⏳ Waiting 2 seconds before next search...")
                time.sleep(2)
        
        logger.info(f"\n{'='*60}")
        logger.info(f"✓ Batch processing complete!")
        logger.info(f"  Successful: {successful}")
        logger.info(f"  Failed: {failed}")
        logger.info(f"  Already cached: {already_cached}")
        logger.info(f"  Total companies: {len(unique_companies)}")
        logger.info(f"{'='*60}")
        
        return results
    
    def export_contact_to_json(self, company_name: str, contact_info: Dict) -> Optional[str]:
        """Export a single contact to a JSON file"""
        if not os.path.exists(self.export_dir):
            os.makedirs(self.export_dir)
        
        # Create safe filename from company name
        safe_name = re.sub(r'[^\w\s-]', '', company_name).strip()
        safe_name = re.sub(r'[-\s]+', '_', safe_name)
        timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        filename = f"{self.export_dir}/{safe_name}_{timestamp}.json"
        
        try:
            with open(filename, 'w', encoding='utf-8') as f:
                json.dump(contact_info, f, indent=2, ensure_ascii=False)
            logger.info(f"📤 Exported to: {filename}")
            return filename
        except Exception as e:
            logger.error(f"Failed to export contact: {e}")
            return None
    
    def export_all_cached_contacts(self, output_file: str = None) -> Optional[str]:
        """Export all cached contacts to a single JSON file"""
        if not output_file:
            timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
            output_file = f"all_contacts_{timestamp}.json"
        
        # Get all companies from cache
        all_companies = self.cache.get_all_cached_companies()
        
        if not all_companies:
            logger.warning("No contacts in cache to export")
            return None
        
        logger.info(f"Exporting {len(all_companies)} contacts from cache...")
        
        all_contacts = {}
        for company_name in all_companies:
            contact = self.cache.get_contact(company_name)
            if contact:
                all_contacts[company_name] = contact
        
        try:
            with open(output_file, 'w', encoding='utf-8') as f:
                json.dump(all_contacts, f, indent=2, ensure_ascii=False)
            logger.info(f"✓ Exported {len(all_contacts)} contacts to: {output_file}")
            return output_file
        except Exception as e:
            logger.error(f"Failed to export all contacts: {e}")
            return None
    
    def toggle_auto_export(self) -> bool:
        """Toggle auto-export on/off"""
        self.auto_export = not self.auto_export
        
        if self.auto_export and not os.path.exists(self.export_dir):
            os.makedirs(self.export_dir)
            logger.info(f"Created export directory: {self.export_dir}")
        
        status = "enabled" if self.auto_export else "disabled"
        logger.info(f"📤 Auto-export {status}")
        return self.auto_export
    
    def search_specific_company(self, company_name: str, country: str = None) -> Optional[Dict]:
        """Interactive search for a specific company (for CLI use)"""
        print(f"\nSearching for: {company_name}")
        print("=" * 70)
        
        contact_info = self.get_contact_info(company_name, country)
        
        if contact_info:
            self._print_contact_info(contact_info)
        else:
            print("\n✗ No contact information found")
        
        return contact_info
    
    def _print_contact_info(self, contact_info: Dict):
        """Pretty print contact information"""
        print("\n✓ Contact Information Found:")
        print("-" * 70)
        print(f"Company:  {contact_info.get('company_name', 'N/A')}")
        print(f"Phone:    {contact_info.get('phone', 'N/A')}")
        print(f"Email:    {contact_info.get('email', 'N/A')}")
        print(f"Address:  {contact_info.get('address', 'N/A')}")
        print(f"Website:  {contact_info.get('website', 'N/A')}")
        print(f"Country:  {contact_info.get('country', 'N/A')}")
        
        additional = contact_info.get('additional_info', {})
        if additional and any(additional.values()):
            print(f"\nAdditional Information:")
            for key, value in additional.items():
                if value:
                    print(f"  {key.replace('_', ' ').title()}: {value}")
        
        print(f"\nConfidence: {contact_info.get('confidence', 'N/A')}")
        print(f"Source:     {contact_info.get('source', 'N/A')}")
        if contact_info.get('last_updated'):
            print(f"Cached:     {contact_info.get('last_updated')}")
        print("-" * 70)


def main():
    """Main CLI interface"""
    print("="*70)
    print("           Supplier Contact Information Finder")
    print("="*70)
    print()
    print("This tool helps you find contact information for your suppliers.")
    print("It uses Tavily for web search and OpenAI GPT for information extraction.")
    print("All results are cached to avoid duplicate API calls.")
    print()
    
    # Check for API keys
    tavily_key = os.getenv("TAVILY_API_KEY")
    openai_key = os.getenv("OPENAI_API_KEY")
    
    if not tavily_key:
        print("⚠️  TAVILY_API_KEY not found in environment variables")
        tavily_key = input("Enter your Tavily API key (or press Enter to exit): ").strip()
        if not tavily_key:
            print("Cannot proceed without Tavily API key. Exiting.")
            return
    
    if not openai_key:
        print("⚠️  OPENAI_API_KEY not found in environment variables")
        openai_key = input("Enter your OpenAI API key (or press Enter to exit): ").strip()
        if not openai_key:
            print("Cannot proceed without OpenAI API key. Exiting.")
            return
    
    # Initialize system
    try:
        finder = ContactFinder(tavily_api_key=tavily_key, openai_api_key=openai_key)
    except Exception as e:
        print(f"\n❌ Failed to initialize: {e}")
        return
    
    # Show cache stats
    stats = finder.cache.get_cache_stats()
    print(f"\n📊 Cache Statistics:")
    print(f"   Total cached companies: {stats['total_cached']}")
    print(f"   With phone: {stats['with_phone']}")
    print(f"   With email: {stats['with_email']}")
    
    while True:
        print("\n" + "="*70)
        print("Options:")
        print("1. Search for specific company")
        print("2. Process JSON file (batch search)")
        print("3. View all cached companies")
        print("4. View cache statistics")
        print("5. Export single company to JSON")
        print("6. Export all cached contacts to JSON")
        print("7. Toggle auto-export (currently: {})".format("ON" if finder.auto_export else "OFF"))
        print("8. Exit")
        print("="*70)
        
        choice = input("\nSelect option (1-8): ").strip()
        
        if choice == "1":
            company_name = input("\nEnter company name: ").strip()
            if company_name:
                country = input("Enter country (optional, press Enter to skip): ").strip()
                if not country:
                    country = None
                finder.search_specific_company(company_name, country)
            else:
                print("Company name cannot be empty!")
        
        elif choice == "2":
            json_file = input("\nEnter path to JSON file: ").strip()
            if os.path.exists(json_file):
                limit_input = input("Limit number of new searches? (press Enter for no limit, or enter a number): ").strip()
                limit = int(limit_input) if limit_input.isdigit() else None
                
                print("\n⏳ Processing... This may take a while depending on the number of companies.")
                results = finder.get_contacts_from_json(json_file, limit=limit)
                
                # Save results
                output_file = json_file.replace('.json', '_with_contacts.json')
                with open(output_file, 'w', encoding='utf-8') as f:
                    json.dump(results, f, indent=2, ensure_ascii=False)
                
                print(f"\n✓ Results saved to: {output_file}")
            else:
                print("❌ File not found!")
        
        elif choice == "3":
            cached = finder.cache.get_all_cached_companies()
            if cached:
                print(f"\n📋 Cached companies ({len(cached)}):")
                for idx, company in enumerate(cached, 1):
                    print(f"  {idx}. {company}")
            else:
                print("\n📋 No companies cached yet")
        
        elif choice == "4":
            stats = finder.cache.get_cache_stats()
            print(f"\n📊 Cache Statistics:")
            print(f"   Total cached companies: {stats['total_cached']}")
            print(f"   Companies with phone: {stats['with_phone']}")
            print(f"   Companies with email: {stats['with_email']}")
        
        elif choice == "5":
            # Export single company to JSON
            company_name = input("\nEnter company name to export: ").strip()
            if company_name:
                contact = finder.cache.get_contact(company_name)
                if contact:
                    output_file = finder.export_contact_to_json(company_name, contact)
                    if output_file:
                        print(f"\n✓ Exported to: {output_file}")
                else:
                    print(f"\n❌ Company '{company_name}' not found in cache")
            else:
                print("❌ Company name cannot be empty!")
        
        elif choice == "6":
            # Export all cached contacts
            output_file = input("\nEnter output filename (press Enter for default): ").strip()
            if not output_file:
                output_file = None
            result = finder.export_all_cached_contacts(output_file)
            if result:
                print(f"\n✓ All contacts exported to: {result}")
            else:
                print("\n❌ Export failed or no contacts to export")
        
        elif choice == "7":
            # Toggle auto-export
            status = finder.toggle_auto_export()
            print(f"\n📤 Auto-export is now: {'ON' if status else 'OFF'}")
            if status:
                print(f"   Contacts will be saved to: {finder.export_dir}/")
        
        elif choice == "8":
            print("\n👋 Goodbye!")
            break
        
        else:
            print("❌ Invalid option! Please select 1-8.")


if __name__ == "__main__":
    main()
