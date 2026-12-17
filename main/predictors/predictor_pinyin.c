/*
 * SPDX-License-Identifier: GPL-3.0-only
 *
 * Strategy 2 (F2): Full Pinyin (全拼) next-character predictor.
 * Uses the standard Mandarin Pinyin legal syllable table (声母 + 韵母 rules)
 * with greedy syllable segmentation for continuous Pinyin typing.
 */
#include "predictor_strategy.h"

#include <ctype.h>
#include <stdbool.h>
#include <string.h>

/* Standard Mandarin Pinyin legal syllables (alphabetically grouped, v = ü). */
static const char *const s_pinyin_syllables[] = {
    "a", "ai", "an", "ang", "ao",
    "ba", "bai", "ban", "bang", "bao", "bei", "ben", "beng", "bi", "bian", "biao", "bie", "bin", "bing", "bo", "bu",
    "ca", "cai", "can", "cang", "cao", "ce", "cen", "ceng", "cha", "chai", "chan", "chang", "chao", "che", "chen",
    "cheng", "chi", "chong", "chou", "chu", "chua", "chuai", "chuan", "chuang", "chui", "chun", "chuo", "ci", "cong",
    "cou", "cu", "cuan", "cui", "cun", "cuo",
    "da", "dai", "dan", "dang", "dao", "de", "dei", "den", "deng", "di", "dia", "dian", "diao", "die", "ding", "diu",
    "dong", "dou", "du", "duan", "dui", "dun", "duo",
    "e", "ei", "en", "eng", "er",
    "fa", "fan", "fang", "fei", "fen", "feng", "fo", "fou", "fu",
    "ga", "gai", "gan", "gang", "gao", "ge", "gei", "gen", "geng", "gong", "gou", "gu", "gua", "guai", "guan",
    "guang", "gui", "gun", "guo",
    "ha", "hai", "han", "hang", "hao", "he", "hei", "hen", "heng", "hong", "hou", "hu", "hua", "huai", "huan",
    "huang", "hui", "hun", "huo",
    "ji", "jia", "jian", "jiang", "jiao", "jie", "jin", "jing", "jiong", "jiu", "ju", "juan", "jue", "jun",
    "ka", "kai", "kan", "kang", "kao", "ke", "kei", "ken", "keng", "kong", "kou", "ku", "kua", "kuai", "kuan",
    "kuang", "kui", "kun", "kuo",
    "la", "lai", "lan", "lang", "lao", "le", "lei", "leng", "li", "lia", "lian", "liang", "liao", "lie", "lin",
    "ling", "liu", "lo", "long", "lou", "lu", "luan", "lun", "luo", "lv", "lve",
    "ma", "mai", "man", "mang", "mao", "me", "mei", "men", "meng", "mi", "mian", "miao", "mie", "min", "ming", "miu",
    "mo", "mou", "mu",
    "na", "nai", "nan", "nang", "nao", "ne", "nei", "nen", "neng", "ni", "nian", "niang", "niao", "nie", "nin",
    "ning", "niu", "nong", "nou", "nu", "nuan", "nun", "nuo", "nv", "nve",
    "o", "ou",
    "pa", "pai", "pan", "pang", "pao", "pei", "pen", "peng", "pi", "pian", "piao", "pie", "pin", "ping", "po", "pou", "pu",
    "qi", "qia", "qian", "qiang", "qiao", "qie", "qin", "qing", "qiong", "qiu", "qu", "quan", "que", "qun",
    "ran", "rang", "rao", "re", "ren", "reng", "ri", "rong", "rou", "ru", "rua", "ruan", "rui", "run", "ruo",
    "sa", "sai", "san", "sang", "sao", "se", "sen", "seng", "sha", "shai", "shan", "shang", "shao", "she", "shei",
    "shen", "sheng", "shi", "shou", "shu", "shua", "shuai", "shuan", "shuang", "shui", "shun", "shuo", "si", "song",
    "sou", "su", "suan", "sui", "sun", "suo",
    "ta", "tai", "tan", "tang", "tao", "te", "tei", "teng", "ti", "tian", "tiao", "tie", "ting", "tong", "tou",
    "tu", "tuan", "tui", "tun", "tuo",
    "wa", "wai", "wan", "wang", "wei", "wen", "weng", "wo", "wu",
    "xi", "xia", "xian", "xiang", "xiao", "xie", "xin", "xing", "xiong", "xiu", "xu", "xuan", "xue", "xun",
    "ya", "yan", "yang", "yao", "ye", "yi", "yin", "ying", "yo", "yong", "you", "yu", "yuan", "yue", "yun",
    "za", "zai", "zan", "zang", "zao", "ze", "zei", "zen", "zeng", "zha", "zhai", "zhan", "zhang", "zhao", "zhe",
    "zhei", "zhen", "zheng", "zhi", "zhong", "zhou", "zhu", "zhua", "zhuai", "zhuan", "zhuang", "zhui", "zhun",
    "zhuo", "zi", "zong", "zou", "zu", "zuan", "zui", "zun", "zuo",
};

#define PINYIN_SYLLABLE_COUNT (sizeof(s_pinyin_syllables) / sizeof(s_pinyin_syllables[0]))

static bool is_valid_syllable(const char *s, size_t len)
{
    for (size_t i = 0; i < PINYIN_SYLLABLE_COUNT; i++) {
        if (strlen(s_pinyin_syllables[i]) == len && strncmp(s_pinyin_syllables[i], s, len) == 0) {
            return true;
        }
    }
    return false;
}

static bool has_syllable_prefix(const char *s, size_t len)
{
    for (size_t i = 0; i < PINYIN_SYLLABLE_COUNT; i++) {
        if (strncmp(s_pinyin_syllables[i], s, len) == 0) {
            return true;
        }
    }
    return false;
}

/*
 * For continuous Pinyin (e.g. "niha", "zhongg"), strip complete leading syllables
 * greedily so we predict based on the active trailing syllable fragment.
 */
static size_t find_active_syllable_offset(const char *token, size_t len)
{
    size_t pos = 0;
    while (pos < len) {
        size_t rem = len - pos;
        if (has_syllable_prefix(token + pos, rem)) {
            break;
        }
        /* Find longest valid syllable at token + pos (max pinyin syllable length is 6). */
        size_t max_try = (rem > 6) ? 6 : rem;
        size_t best = 0;
        for (size_t try_len = max_try; try_len >= 1; try_len--) {
            if (is_valid_syllable(token + pos, try_len)) {
                best = try_len;
                break;
            }
        }
        if (best > 0) {
            pos += best;
        } else {
            pos++;
        }
    }
    return pos;
}

/* Weight bonus for common Pinyin next letters (vowels & n/g/h). */
static uint16_t pinyin_letter_prior(char ch)
{
    switch (ch) {
    case 'i': case 'a': case 'e': case 'u': case 'o':
        return 14;
    case 'n': case 'g': case 'h':
        return 12;
    default:
        return 6;
    }
}

static void pinyin_predict(const char *history, size_t len, predict_result_t *out)
{
    if (!history || len == 0 || !out) {
        return;
    }

    /* Extract trailing lowercase letter sequence (spaces & digits commit/split pinyin). */
    size_t start = len;
    while (start > 0 && isalpha((unsigned char)history[start - 1])) {
        start--;
    }
    size_t tok_len = len - start;
    if (tok_len == 0) {
        return;
    }

    const char *token = history + start;
    size_t seg_off = find_active_syllable_offset(token, tok_len);
    const char *cur = token + seg_off;
    size_t cur_len = tok_len - seg_off;
    if (cur_len == 0) {
        return;
    }

    uint16_t votes[26] = {0};
    bool is_complete = false;

    for (size_t i = 0; i < PINYIN_SYLLABLE_COUNT; i++) {
        const char *syl = s_pinyin_syllables[i];
        size_t slen = strlen(syl);
        if (slen < cur_len) {
            continue;
        }
        if (strncmp(syl, cur, cur_len) != 0) {
            continue;
        }
        if (slen == cur_len) {
            is_complete = true;
            continue;
        }
        char next = syl[cur_len];
        if (next >= 'a' && next <= 'z') {
            /* Shorter direct completions (1 step away) receive higher weight. */
            uint16_t step_bonus = (slen == cur_len + 1) ? 24 : 10;
            votes[next - 'a'] += (uint16_t)(step_bonus + pinyin_letter_prior(next));
        }
    }

    uint16_t max_vote = 0;
    for (int i = 0; i < 26; i++) {
        if (votes[i] > max_vote) {
            max_vote = votes[i];
        }
    }

    if (max_vote > 0) {
        for (int i = 0; i < 26; i++) {
            if (votes[i] > 0) {
                uint8_t score = (uint8_t)(130 + ((uint32_t)votes[i] * 120U) / max_vote);
                predict_result_add(out, (char)('a' + i), score);
            }
        }
    }

    /*
     * If the fragment is already a complete legal syllable (e.g. "zhong", "hao", "ni"),
     * highlight Space (IME candidate confirm) prominently; if no extensions exist at all,
     * Space becomes the top recommendation alongside common next-syllable initials.
     */
    if (is_complete) {
        predict_result_add(out, ' ', (max_vote == 0) ? 240 : 175);
        if (max_vote == 0) {
            static const char k_common_initials[] = "dshzwy";
            for (size_t k = 0; k_common_initials[k] != '\0'; k++) {
                predict_result_add(out, k_common_initials[k], (uint8_t)(120 - k * 10));
            }
        }
    }
}

const predictor_strategy_t g_predictor_pinyin = {
    .name = "pinyin",
    .init = NULL,
    .reset = NULL,
    .on_char = NULL,
    .predict = pinyin_predict,
};
