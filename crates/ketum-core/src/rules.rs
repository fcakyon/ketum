use std::borrow::Cow;
use std::sync::OnceLock;

use fancy_regex::{Regex as FancyRegex, RegexBuilder};
use regex::Regex;

use crate::unicode::{
    CharIndex, fold_for_search, is_python_word_char, mapped_span, normalize_and_fold_with_map,
    normalize_digits_1to1,
};

pub const MODEL_ID: &str = "fastino/gliner2-privacy-filter-PII-multi";
pub const MODEL_REVISION: &str = "1cb4166094dc58fa8d836429f060d6c95f62b495";

pub const MAX_TEXT_CHARS: usize = 131_072;
pub const MAX_BATCH_ITEMS: usize = 256;
pub const MAX_CHUNK_CHARS: usize = 1_400;
pub const MAX_CHUNK_TOKENS: usize = 384;
pub const CHUNK_OVERLAP_CHARS: usize = 160;
pub const INFERENCE_BATCH_SIZE: usize = 8;

/// Pruned 11-label set validated across EN/TR/AR/ES/FR with GLiNER2.
pub const LABELS: [&str; 11] = [
    // Government IDs
    "national_id_number",
    "passport_number",
    "tax_id",
    // Financial details
    "iban",
    "bank_account",
    "routing_number",
    "card_number",
    "card_cvv",
    // Credentials and secrets
    "password",
    "api_key",
    "access_token",
];

/// A char-indexed span tagged with a placeholder category.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct CategorizedSpan {
    pub left: usize,
    pub right: usize,
    pub category: &'static str,
}

/// Map a model label to its typed placeholder category.
pub fn label_to_category(label: &str) -> &'static str {
    match label {
        "iban" | "bank_account" | "routing_number" => "ACCOUNT",
        "card_number" | "card_cvv" => "CARD",
        "government_id" | "national_id_number" | "passport_number" | "drivers_license_number" => {
            "GOV_ID"
        }
        "tax_id" => "TAX_REF",
        "password" | "api_key" | "access_token" | "secret" => "SECRET",
        _ => "REDACTED",
    }
}

/// Return true if a label requires digits to survive precision filtering.
pub fn is_digit_required_label(label: &str) -> bool {
    matches!(
        label_to_category(label),
        "ACCOUNT" | "CARD" | "GOV_ID" | "TAX_REF"
    )
}

/// Return true if a label belongs to the secret category.
pub fn is_secret_label(label: &str) -> bool {
    label_to_category(label) == "SECRET"
}

/// Return merge precedence for overlapping spans (higher wins).
pub fn category_priority(category: &str) -> u8 {
    match category {
        "SECRET" => 6,
        "CARD" => 5,
        "GOV_ID" => 4,
        "TAX_REF" => 3,
        "ACCOUNT" => 2,
        "FINANCIAL_NOTE" => 1,
        _ => 0,
    }
}

#[derive(Clone, Copy)]
enum TargetKind {
    Raw,
    Digits,
    Folded,
}

struct RuleSpec {
    pattern: &'static FancyRegex,
    target: TargetKind,
    group: usize,
    category: &'static str,
}

fn compile_regex(slot: &'static OnceLock<Regex>, pattern: &str) -> &'static Regex {
    slot.get_or_init(|| Regex::new(pattern).expect("static regex pattern must compile"))
}

fn compile_fancy(slot: &'static OnceLock<FancyRegex>, pattern: &str) -> &'static FancyRegex {
    slot.get_or_init(|| FancyRegex::new(pattern).expect("static fancy regex pattern must compile"))
}

fn span_norm_strip_re() -> &'static Regex {
    static RE: OnceLock<Regex> = OnceLock::new();
    compile_regex(&RE, r"[\s.-]+")
}

fn leading_label_prefix_re() -> &'static FancyRegex {
    static RE: OnceLock<FancyRegex> = OnceLock::new();
    compile_fancy(
        &RE,
        r"(?i)^(?:iban|cvv|cvc|ssn)(?![\p{L}\p{N}_])\s*[:=#-]?\s*",
    )
}

fn non_id_fullmatch_re() -> &'static Regex {
    static RE: OnceLock<Regex> = OnceLock::new();
    compile_regex(
        &RE,
        r"\A(?:(?:19|20)[0-9]{2}[-/.](?:0?[1-9]|1[0-2])[-/.](?:0?[1-9]|[12][0-9]|3[01])|[0-9]{1,2}:[0-9]{2}(?::[0-9]{2})?|[0-9]{1,3}(?:\.[0-9]{1,3}){3})\z",
    )
}

fn reference_before_re() -> &'static FancyRegex {
    static RE: OnceLock<FancyRegex> = OnceLock::new();
    compile_fancy(
        &RE,
        r"(?i)(?<![\p{L}\p{N}_])(?:commit|sha|hash|rev(?:ision)?|pr|issue|build|deploy|release|tag|ticket|order|room|sprint|epoch)\s*#?\s*$",
    )
}

fn year_fullmatch_re() -> &'static Regex {
    static RE: OnceLock<Regex> = OnceLock::new();
    compile_regex(&RE, r"\A(?:19|20)[0-9]{2}\z")
}

fn explicit_account_label_before_re() -> &'static Regex {
    static RE: OnceLock<Regex> = OnceLock::new();
    compile_regex(
        &RE,
        r"(?i)(?:account|acct|hesap|cuenta|compte|حساب)\s*(?:number|no\.?|numara[\p{L}\p{N}_]*|#)?\s*[:=#-]?\s*$",
    )
}

fn account_iban_re() -> &'static FancyRegex {
    static RE: OnceLock<FancyRegex> = OnceLock::new();
    compile_fancy(
        &RE,
        r"(?<![\p{L}\p{N}_])(?:[A-Z]{2}[0-9]{2}(?:[ ]?[A-Z0-9]){11,30}|[A-Za-z]{2}[0-9]{2}[A-Za-z0-9]{11,30})(?![\p{L}\p{N}_])",
    )
}

fn account_labeled_re() -> &'static FancyRegex {
    static RE: OnceLock<FancyRegex> = OnceLock::new();
    compile_fancy(
        &RE,
        concat!(
            r"(?<![\p{L}\p{N}_])(?:",
            r"routing\s+number|swift\s*(?:code|bic)|sort\s+code|",
            r"bank\s+account(?:\s+(?:number|no\.?))?|account\s+(?:number|no\.?)|iban|",
            r"banka\s+hesa[bp](?:\s+no\.?|\s+numara[\p{L}\p{N}_]*)?|hesap\s+numara[\p{L}\p{N}_]*|hesap\s+no\.?|",
            r"رقم\s+الحساب(?:\s+البنكي)?|الحساب\s+البنكي|رقم\s+الآيبان|الآيبان|ايبان|",
            r"n[uú]mero\s+de\s+cuenta|cuenta\s+bancaria|",
            r"num[eé]ro\s+de\s+compte|compte\s+bancaire",
            r")\s*[:=#]?\s*((?:[a-z]{2,4}[ -]?)?[0-9][0-9a-z -]{3,32}[0-9])(?![0-9a-z])",
        ),
    )
}

fn card_candidate_re() -> &'static FancyRegex {
    static RE: OnceLock<FancyRegex> = OnceLock::new();
    compile_fancy(
        &RE,
        r"(?<![A-Za-z0-9])[0-9](?:[ -]?[0-9]){12,18}(?![A-Za-z0-9])",
    )
}

fn card_cvv_re() -> &'static FancyRegex {
    static RE: OnceLock<FancyRegex> = OnceLock::new();
    compile_fancy(
        &RE,
        r"(?i)(?<![\p{L}\p{N}_])(?:card\s+)?(?:cvv|cvc)\s*[:=#]?\s*([0-9]{3,4})(?![\p{L}\p{N}_])",
    )
}

fn gov_id_labeled_re() -> &'static FancyRegex {
    static RE: OnceLock<FancyRegex> = OnceLock::new();
    compile_fancy(
        &RE,
        concat!(
            r"(?<![\p{L}\p{N}_])(?:",
            r"social\s+security\s+(?:number|no\.?)|ssn|",
            r"national\s+id(?:\s+(?:number|no\.?))?|",
            r"passport\s+(?:number|no\.?)|driver'?s\s+licen[cs]e\s+(?:number|no\.?)|",
            r"t\.?c\.?\s*kimlik(?:\s+no\.?|\s+numara[\p{L}\p{N}_]*)?|tc\s+no\.?|",
            r"pasaport(?:\s+no\.?|\s+numara[\p{L}\p{N}_]*)?|",
            r"رقم\s+الهوية(?:\s+الوطنية)?|الهوية\s+الوطنية|رقم\s+جواز\s+السفر|جواز\s+السفر|",
            r"n[uú]mero\s+de\s+identidad|pasaporte|",
            r"num[eé]ro\s+de\s+s[eé]curit[eé]\s+sociale|passeport",
            r")\s*[:=#]?\s*((?:[a-z]{1,3}[-]?)?[0-9][0-9a-z -]{3,24}[0-9])(?![0-9a-z])",
        ),
    )
}

fn tax_ref_labeled_re() -> &'static FancyRegex {
    static RE: OnceLock<FancyRegex> = OnceLock::new();
    compile_fancy(
        &RE,
        concat!(
            r"(?<![\p{L}\p{N}_])(?:",
            r"tax\s+(?:id|number|identification(?:\s+number)?)|vat\s+(?:id|number)|",
            r"vergi\s+(?:kimlik(?:\s+no\.?|\s+numara[\p{L}\p{N}_]*)?|no\.?|numara[\p{L}\p{N}_]*)|vkn|",
            r"الرقم\s+الضريبي|رقم\s+ضريبي|",
            r"n[uú]mero\s+fiscal|identificaci[oó]n\s+fiscal|num[eé]ro\s+fiscal",
            r")\s*[:=#]?\s*((?:[a-z]{1,3}[-]?)?[0-9][0-9a-z -]{3,24}[0-9])(?![0-9a-z])",
        ),
    )
}

fn secret_kv_re() -> &'static FancyRegex {
    static RE: OnceLock<FancyRegex> = OnceLock::new();
    compile_fancy(
        &RE,
        r#"(?i)(?:(?<=_)|(?<![A-Za-z0-9]))(?:api[_ -]?key|access[_ -]?token|password|passcode|passphrase|secret|client[_ -]?secret|db[_ -]?password|şifre[\p{L}\p{N}_]*|sifre[\p{L}\p{N}_]*|parola[\p{L}\p{N}_]*|كلمة\s+(?:المرور|السر)|contraseña|mot\s+de\s+passe)['"]?\s*[:=]\s*['"]?([^\s,;'"\)\(\[\]{}]+?)(?=[,.;:'"\)\]\}]*(?:\s|$))"#,
    )
}

fn secret_token_re() -> &'static FancyRegex {
    static RE: OnceLock<FancyRegex> = OnceLock::new();
    compile_fancy(
        &RE,
        r"(?<![\p{L}\p{N}_])(?:(?:sk|gh[opusr]|github_pat|xox[baprs]|glpat)[_-][A-Za-z0-9_-]{12,}(?![\p{L}\p{N}_])|AKIA[0-9A-Z]{16}(?![\p{L}\p{N}_])|AIza[0-9A-Za-z_-]{35})",
    )
}

fn secret_bearer_re() -> &'static FancyRegex {
    static RE: OnceLock<FancyRegex> = OnceLock::new();
    compile_fancy(
        &RE,
        r#"(?i)(?<![\p{L}\p{N}_])Bearer\s+([A-Za-z0-9._~+/-]{15,}[A-Za-z0-9_~+/=-])(?=[,.;:'"\)\]\}]*(?:\s|$))"#,
    )
}

fn secret_context_re() -> &'static FancyRegex {
    static RE: OnceLock<FancyRegex> = OnceLock::new();
    compile_fancy(
        &RE,
        concat!(
            r"(?<![\p{L}\p{N}_])(?:pass(?:word|code|phrase)|pwd|pin|şifre[\p{L}\p{N}_]*|sifre[\p{L}\p{N}_]*|parola[\p{L}\p{N}_]*|",
            r"secret|token|api[\s_-]?key|access[\s_-]?key|recovery|backup[\s_-]?code|",
            r"otp|auth|credential[\p{L}\p{N}_]*|login|",
            r"giriş\s+kod[\p{L}\p{N}_]*|giris\s+kod[\p{L}\p{N}_]*|doğrulama\s+kod[\p{L}\p{N}_]*|dogrulama\s+kod[\p{L}\p{N}_]*|",
            r"كلمة\s+المرور|كلمة\s+السر|رمز\s+التحقق|الرقم\s+السري|",
            r"contraseña|mot\s+de\s+passe)(?![\p{L}\p{N}_])",
        ),
    )
}

fn card_context_re() -> &'static FancyRegex {
    static RE: OnceLock<FancyRegex> = OnceLock::new();
    compile_fancy(
        &RE,
        concat!(
            r"(?<![\p{L}\p{N}_])(?:card|credit|debit|visa|mastercard|amex|cvv|cvc|csc|cid|security\s+code|",
            r"kart[\p{L}\p{N}_]*|güvenlik\s+kod[\p{L}\p{N}_]*|guvenlik\s+kod[\p{L}\p{N}_]*|",
            r"بطاقة|البطاقة|رمز\s+الأمان|",
            r"tarjeta|código\s+de\s+seguridad|codigo\s+de\s+seguridad|",
            r"carte|cryptogramme|code\s+de\s+sécurité|code\s+de\s+securite)(?![\p{L}\p{N}_])",
        ),
    )
}

fn financial_sentence_re() -> &'static FancyRegex {
    static RE: OnceLock<FancyRegex> = OnceLock::new();
    compile_fancy(
        &RE,
        concat!(
            r"(?<![\p{L}\p{N}_])(?:",
            r"(?:salary|salaries|",
            r"(?:annual|personal|net|gross)\s+income|income\s+(?:statement|tax)|",
            r"tax\s+return|w-2|form\s+1099|1099-(?:nec|misc|k|int|div)|",
            r"bank\s+statement|pay\s*stub|payslip|payroll|base\s+pay|",
            r"compensation\s+package|total\s+comp(?:ensation)?|take-home\s+pay|(?:i|he|she|they)\s+earns?|employment\s+contract\s+rate|hourly\s+wage|annual\s+bonus|",
            r"wire\s+transfer|direct\s+deposit|",
            r"maaş[\p{L}\p{N}_]*|",
            r"maas(?:[iuem]|lar[iı])?\s+(?:bordro[\p{L}\p{N}_]*|[oö]dem[\p{L}\p{N}_]*|tutar[\p{L}\p{N}_]*|zam[\p{L}\p{N}_]*|hesap[\p{L}\p{N}_]*|[0-9][0-9.,]*\s*(?:tl|try|lira|usd|eur|bin(?![\p{L}\p{N}_])|\$|€|₺))|",
            r"(?:ayl[iı]k|net|br[uü]t)\s+maas[\p{L}\p{N}_]*|",
            r"bordro[\p{L}\p{N}_]*|",
            r"vergi\s+(?:beyan[\p{L}\p{N}_]*|levha[\p{L}\p{N}_]*)|",
            r"hesap\s+ekstresi|",
            r"الراتب|راتب(?:ي|ك|ه|ها|هم)?|كشف\s+(?:الحساب|حساب)|قسيمة\s+الراتب|الإقرار\s+الضريبي|إقرار\s+ضريبي|تحويل\s+بنكي|",
            r"salario|sueldo|n[oó]mina|extracto\s+bancario|declaraci[oó]n\s+de\s+(?:la\s+)?renta|",
            r"salaire|fiche\s+de\s+paie|bulletin\s+de\s+paie|relev[eé]\s+bancaire|d[eé]claration\s+d['’]imp[oô]ts)(?:(?<=[\p{L}\p{N}_])(?![\p{L}\p{N}_])|(?<![\p{L}\p{N}_])(?=[\p{L}\p{N}_]))",
            r"|maas(?:[iuem]|lar[iı])?\s*[:=]\s*\S",
            r")",
        ),
    )
}

/// Match every number in a pay or bank sentence, with a group set on the ones that stay readable: links, dates, years,
/// versions, form numbers and counts under 100 without a currency, scale or pay period.
fn financial_amount_re() -> &'static FancyRegex {
    static RE: OnceLock<FancyRegex> = OnceLock::new();
    const START: &str = r"(?:(?<![\p{L}\p{N}_#])|(?<![\d#])(?=\d{4}|\d{1,3}[.,٬'’]\d{3}(?!\d)))";
    const CODE: &str = r"(?:usd|eur|gbp|chf|cad|aud|inr|rs|sek|nok|dkk|pln|(?-i:TRY)|tl|sar|aed|kr|zł|l[iİ]ra\p{L}*|d[oó]lar\p{L}*|dollars?|euros?|avro\p{L}*|sterl[iİ]n\p{L}*|pounds?|pesos?|francs?|ريالا?|درهم|دولار|يورو|جنيه|دينار)";
    const SCALE: &str = r"(?:\s?(?:k|m|b[iİ]n\p{L}{0,4}|m[iİ]lyon\p{L}*|mil|mille|mill[oó]n(?:es)?|thousand|millions?|ألفا?|الف|آلاف|مليون|ملايين)(?![\p{L}\p{N}_])|\s?[km](?=(?:usd|eur|gbp|chf|tl)(?![\p{L}\p{N}_])))";
    // Atomic, so a guard after the number can never cut it short and leave its tail readable.
    const NUMBER: &str =
        r"(?>\d{1,3}(?:[ \u{a0}\u{202f}]\d{3}(?!\d)){1,6}(?:[.,٫]\d+)?|\d+(?:[.,٬٫'’]\d+)*)";
    const DATED: &str = r"https?://\S+|(?<![\p{L}\p{N}_])v\d[\d.]*|(?<!\d)(?:\d{4}-\d{2}-\d{2}|\d{1,2}(?:(?:\.\d{1,2})+\.|(?:/\d{1,2})+/)\d{1,4})(?!\d)";
    const YEAR: &str = r"(?:19|20)\d{2}(?!\d|[.,٬٫'’]\d)";
    const SMALL: &str = r"(?:1099|\d{1,2})(?!\d|[.,٬٫'’]\d|[ \u{a0}\u{202f}]\d{3}(?!\d))";
    const RANGE: &str = r"(?:\s?[-–—/]\s?|\s(?:to|and|or|ila|ile|y|a|o|et|à|ou|إلى)\s|\sو\s?)";
    const RATE: &str = r"(?:\s?/\s?|\s(?:(?:per|an?|al|por|par|l['’])\s?)?)(?:h|hr|hour|heure|hora|day|wk|week|mo|month|mois|mes|yr|year|an|año|annum|saat|gün|ay|yıl|hourly|weekly|monthly|yearly|annually)(?!\p{L})";
    RE.get_or_init(|| {
        let before = format!(r"(?:[$€£₺¥₹]|(?<![\p{{L}}\p{{N}}_]){CODE})[:\s]{{0,2}}");
        let after = format!(
            r"\s{{0,2}}(?:[$€£₺¥₹](?:{NUMBER}{SCALE}?)?|{CODE}(?![\p{{L}}\p{{N}}_])(?:\s(?!{YEAR}){NUMBER}(?!{SCALE}))?)"
        );
        let amount = format!("{NUMBER}{SCALE}?");
        RegexBuilder::new(&format!(
            "(?i)({DATED}|{START}{YEAR}(?=\\s(?:[$€£₺¥₹]\\d|{CODE}\\s?\\d)))|{before}{amount}(?:[-–—]{amount})?(?:{after})?|{START}(?:{NUMBER}(?:{SCALE}(?:{after})?|{after}|(?={RATE}))|(?!{YEAR}\\s){NUMBER}(?={RANGE}(?:{before})?{NUMBER}(?:{SCALE}|{after}))|({YEAR}|{SMALL})|{NUMBER})"
        ))
        // A long line must not stop the search halfway. Each match is bounded, so the work stays linear.
        .backtrack_limit(usize::MAX)
        .build()
        .expect("static fancy regex pattern must compile")
    })
}

/// Validate Luhn checksums on card-shaped ASCII digit sequences while rejecting epoch timestamps.
pub fn luhn_valid(digits: &str) -> bool {
    let bytes = digits.as_bytes();
    if !(13..=19).contains(&bytes.len()) || !bytes.iter().all(|b| b.is_ascii_digit()) {
        return false;
    }
    if bytes.iter().all(|&b| b == bytes[0]) {
        return false;
    }
    if bytes.len() == 13 && bytes[0] != b'4' {
        return false;
    }
    if bytes.len() != 15 && !matches!(bytes[0], b'2' | b'3' | b'4' | b'5' | b'6' | b'8' | b'9') {
        return false;
    }
    let mut total = 0u32;
    for (idx, &b) in bytes.iter().rev().enumerate() {
        let mut val = (b - b'0') as u32;
        if idx % 2 == 1 {
            val *= 2;
            if val > 9 {
                val -= 9;
            }
        }
        total += val;
    }
    total.is_multiple_of(10)
}

/// Return trimmed per-line sentence `(start, end)` char spans with original offsets.
pub fn sentence_spans(text: &str) -> Vec<(usize, usize)> {
    let chars: Vec<char> = text.chars().collect();
    let total = chars.len();
    let mut spans = Vec::new();

    let mut idx = 0usize;
    while idx < total {
        if chars[idx] == '\n' {
            idx += 1;
            continue;
        }
        let line_start = idx;
        while idx < total && chars[idx] != '\n' {
            idx += 1;
        }
        let line_end = idx;

        let mut seg_start = line_start;
        let mut pos = line_start;
        while pos < line_end {
            let ch = chars[pos];
            if matches!(ch, '.' | '!' | '?' | '؟')
                && pos + 1 < line_end
                && chars[pos + 1].is_whitespace()
                && !is_tc_abbreviation(&chars, line_start, pos)
            {
                let seg_end = pos + 1;
                push_trimmed_span(&chars, seg_start, seg_end, &mut spans);
                let mut next_pos = pos + 1;
                while next_pos < line_end && chars[next_pos].is_whitespace() {
                    next_pos += 1;
                }
                seg_start = next_pos;
                pos = next_pos;
                continue;
            }
            pos += 1;
        }
        push_trimmed_span(&chars, seg_start, line_end, &mut spans);
    }

    spans
}

fn is_tc_abbreviation(chars: &[char], line_start: usize, dot_pos: usize) -> bool {
    if dot_pos < line_start + 3 {
        return false;
    }
    let t_pos = dot_pos - 3;
    let is_match = matches!(chars[t_pos], 'T' | 't')
        && chars[t_pos + 1] == '.'
        && matches!(chars[t_pos + 2], 'C' | 'c')
        && chars[dot_pos] == '.';
    if !is_match {
        return false;
    }
    t_pos == line_start || !is_python_word_char(chars[t_pos - 1])
}

fn push_trimmed_span(chars: &[char], start: usize, end: usize, out: &mut Vec<(usize, usize)>) {
    let mut left = start;
    let mut right = end;
    while left < right && chars[left].is_whitespace() {
        left += 1;
    }
    while right > left && chars[right - 1].is_whitespace() {
        right -= 1;
    }
    if right > left {
        out.push((left, right));
    }
}

/// Detect standalone random-looking credential strings without surrounding cues.
pub fn looks_like_high_entropy_secret(value: &str) -> bool {
    if value.chars().count() < 20 || value.chars().any(char::is_whitespace) {
        return false;
    }
    let has_lower = value.chars().any(char::is_lowercase);
    let has_upper = value.chars().any(char::is_uppercase);
    let has_digit = value.chars().any(|c| c.is_ascii_digit());
    let has_other = value.chars().any(|c| !c.is_alphanumeric());
    let classes =
        u8::from(has_lower) + u8::from(has_upper) + u8::from(has_digit) + u8::from(has_other);
    classes >= 3
}

fn has_span_context(
    pattern: &FancyRegex,
    orig_text: &str,
    char_index: &CharIndex,
    left: usize,
    right: usize,
) -> bool {
    let total = char_index.char_len();
    let before = char_index.slice_chars(orig_text, left.saturating_sub(80), left);
    let span = char_index.slice_chars(orig_text, left, right);
    let after = char_index.slice_chars(orig_text, right, (right + 24).min(total));
    pattern.is_match(&fold_for_search(before)).unwrap_or(false)
        || pattern.is_match(&fold_for_search(span)).unwrap_or(false)
        || pattern.is_match(&fold_for_search(after)).unwrap_or(false)
}

/// Accept model-proposed spans except names, acronyms, and numbers that are clearly not secrets or IDs.
pub fn accept_model_span(
    label: &str,
    orig_text: &str,
    char_index: &CharIndex,
    left: usize,
    right: usize,
) -> bool {
    let span_text = char_index.slice_chars(orig_text, left, right);
    if is_secret_label(label) {
        return has_span_context(secret_context_re(), orig_text, char_index, left, right)
            || looks_like_high_entropy_secret(span_text.trim());
    }
    if !is_digit_required_label(label) {
        return true;
    }
    let body_owned = normalize_digits_1to1(span_text);
    let body = body_owned.trim();
    let digits = body.bytes().filter(u8::is_ascii_digit).count();
    if digits == 0 || non_id_fullmatch_re().is_match(body) {
        return false;
    }
    if has_span_context(secret_context_re(), orig_text, char_index, left, right) {
        return true;
    }
    let before = char_index.slice_chars(orig_text, left.saturating_sub(24), left);
    if digits < 3 || reference_before_re().is_match(before).unwrap_or(false) {
        return false;
    }
    !year_fullmatch_re().is_match(body)
        || has_span_context(card_context_re(), orig_text, char_index, left, right)
        || explicit_account_label_before_re().is_match(before)
}

/// Strip an optional leading label prefix so repeated values normalize consistently.
pub fn trim_leading_span_label(
    orig_text: &str,
    char_index: &CharIndex,
    left: usize,
    right: usize,
) -> (usize, usize) {
    let span = char_index.slice_chars(orig_text, left, right);
    if let Ok(Some(m)) = leading_label_prefix_re().find(span) {
        let rest = &span[m.end()..];
        if rest.chars().next().is_some_and(|ch| !ch.is_whitespace()) {
            let trimmed = left + span[..m.end()].chars().count();
            if trimmed < right {
                return (trimmed, right);
            }
        }
    }
    (left, right)
}

/// Compute a normalized comparison key so repeated entities reuse one placeholder ID.
pub fn normalize_span_value(category: &str, raw: &str) -> String {
    match category {
        "ACCOUNT" | "CARD" | "GOV_ID" | "TAX_REF" => {
            let digits = normalize_digits_1to1(raw);
            span_norm_strip_re().replace_all(&digits, "").to_uppercase()
        }
        "SECRET" | "FINANCIAL_NOTE" => raw.trim().to_owned(),
        _ => fold_for_search(raw)
            .split_whitespace()
            .collect::<Vec<_>>()
            .join(" "),
    }
}

/// Collect deterministic rule spans reusing a caller-owned `CharIndex` and pre-folded identities.
pub fn collect_rule_spans_with_index(
    text: &str,
    raw_index: &CharIndex,
    folded_identities: &[String],
) -> Vec<CategorizedSpan> {
    let ascii_digits: Cow<'_, str> = if text.is_ascii() {
        Cow::Borrowed(text)
    } else {
        Cow::Owned(normalize_digits_1to1(text))
    };
    let digits_index = if text.is_ascii() {
        None
    } else {
        Some(CharIndex::new(&ascii_digits))
    };
    let folded = normalize_and_fold_with_map(text);
    let folded_index = CharIndex::new(&folded.text);

    let specs = [
        RuleSpec {
            pattern: account_iban_re(),
            target: TargetKind::Digits,
            group: 0,
            category: "ACCOUNT",
        },
        RuleSpec {
            pattern: account_labeled_re(),
            target: TargetKind::Folded,
            group: 1,
            category: "ACCOUNT",
        },
        RuleSpec {
            pattern: card_cvv_re(),
            target: TargetKind::Digits,
            group: 1,
            category: "CARD",
        },
        RuleSpec {
            pattern: gov_id_labeled_re(),
            target: TargetKind::Folded,
            group: 1,
            category: "GOV_ID",
        },
        RuleSpec {
            pattern: tax_ref_labeled_re(),
            target: TargetKind::Folded,
            group: 1,
            category: "TAX_REF",
        },
        RuleSpec {
            pattern: secret_kv_re(),
            target: TargetKind::Folded,
            group: 1,
            category: "SECRET",
        },
        RuleSpec {
            pattern: secret_token_re(),
            target: TargetKind::Raw,
            group: 0,
            category: "SECRET",
        },
        RuleSpec {
            pattern: secret_bearer_re(),
            target: TargetKind::Raw,
            group: 1,
            category: "SECRET",
        },
    ];

    let mut spans = Vec::new();
    let d_idx = digits_index.as_ref().unwrap_or(raw_index);

    for spec in &specs {
        let (target_str, target_idx) = match spec.target {
            TargetKind::Raw => (text, raw_index),
            TargetKind::Digits => (ascii_digits.as_ref(), d_idx),
            TargetKind::Folded => (folded.text.as_str(), &folded_index),
        };
        for caps_res in spec.pattern.captures_iter(target_str) {
            if let Ok(caps) = caps_res
                && let Some(m) = caps.get(spec.group)
            {
                push_rule_span(
                    &mut spans,
                    spec.target,
                    target_idx,
                    &folded,
                    m.start(),
                    m.end(),
                    spec.category,
                );
            }
        }
    }

    for m in card_candidate_re()
        .find_iter(ascii_digits.as_ref())
        .flatten()
    {
        let compact: String = m
            .as_str()
            .chars()
            .filter(|&c| c != ' ' && c != '-')
            .collect();
        if luhn_valid(&compact) {
            push_rule_span(
                &mut spans,
                TargetKind::Digits,
                d_idx,
                &folded,
                m.start(),
                m.end(),
                "CARD",
            );
        }
    }

    if financial_sentence_re()
        .is_match(&folded.text)
        .unwrap_or(false)
    {
        for (seg_start, seg_end) in sentence_spans(text) {
            let seg = raw_index.slice_chars(text, seg_start, seg_end);
            if financial_sentence_re()
                .is_match(&fold_for_search(seg))
                .unwrap_or(false)
            {
                let base = d_idx.byte_offset(seg_start);
                for caps in financial_amount_re()
                    .captures_iter(d_idx.slice_chars(&ascii_digits, seg_start, seg_end))
                    .flatten()
                {
                    if let (Some(m), None, None) = (caps.get(0), caps.get(1), caps.get(2)) {
                        push_rule_span(
                            &mut spans,
                            TargetKind::Digits,
                            d_idx,
                            &folded,
                            base + m.start(),
                            base + m.end(),
                            "FINANCIAL_NOTE",
                        );
                    }
                }
            }
        }
    }

    for cleaned in folded_identities {
        for (byte_start, matched) in folded.text.match_indices(cleaned.as_str()) {
            push_rule_span(
                &mut spans,
                TargetKind::Folded,
                &folded_index,
                &folded,
                byte_start,
                byte_start + matched.len(),
                "REDACTED",
            );
        }
    }

    spans
}

/// Collect deterministic pay amount, ID, credential, and literal identity spans.
pub fn collect_rule_spans(text: &str, identities: Option<&[String]>) -> Vec<CategorizedSpan> {
    let raw_index = CharIndex::new(text);
    let folded_identities: Vec<String> = identities
        .into_iter()
        .flatten()
        .map(|s| fold_for_search(s.trim()))
        .filter(|s| !s.is_empty())
        .collect();
    collect_rule_spans_with_index(text, &raw_index, &folded_identities)
}

fn push_rule_span(
    out: &mut Vec<CategorizedSpan>,
    target: TargetKind,
    target_idx: &CharIndex,
    folded: &crate::unicode::FoldedText,
    byte_start: usize,
    byte_end: usize,
    category: &'static str,
) {
    let c_start = target_idx.char_offset(byte_start);
    let c_end = target_idx.char_offset(byte_end);
    let (left, right) = match target {
        TargetKind::Folded => mapped_span(
            c_start,
            c_end,
            folded.start_map.as_deref(),
            folded.end_map.as_deref(),
        ),
        TargetKind::Raw | TargetKind::Digits => (c_start, c_end),
    };
    if left < right {
        out.push(CategorizedSpan {
            left,
            right,
            category,
        });
    }
}

/// Sort and merge overlapping or touching spans while preserving the highest-priority category.
pub fn merge_categorized_spans(mut spans: Vec<CategorizedSpan>) -> Vec<CategorizedSpan> {
    spans.sort_by_key(|s| (s.left, s.right));
    let mut merged: Vec<CategorizedSpan> = Vec::with_capacity(spans.len());
    for span in spans {
        if let Some(prev) = merged.last_mut()
            && span.left <= prev.right
        {
            if category_priority(span.category) > category_priority(prev.category) {
                prev.category = span.category;
            }
            if span.right > prev.right {
                prev.right = span.right;
            }
        } else {
            merged.push(span);
        }
    }
    merged
}
