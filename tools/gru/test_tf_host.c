/*
 * Host-side test for main/tf_infer.c (and Backspace KV-Cache rollback) against models/models.bin.
 * Build:
 *   gcc -O2 -Wall -Wextra -Werror -Imain tools/gru/test_tf_host.c main/tf_infer.c main/gru_infer.c -lm -o /tmp/test_tf_host
 * Run:
 *   /tmp/test_tf_host models/models.bin
 */
#include <assert.h>
#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include "gru_infer.h"
#include "tf_infer.h"

typedef struct __attribute__((packed)) {
    uint32_t magic;
    uint16_t version;
    uint16_t count;
    uint32_t total_size;
    uint32_t reserved;
} pack_hdr_t;

typedef struct __attribute__((packed)) {
    char name[16];
    uint32_t offset;
    uint32_t size;
} pack_entry_t;

static void run_prompt(const tf_model_t *m, const char *prompt)
{
    static tf_state_t st;
    tf_state_reset(&st);
    float probs[TF_MAX_VOCAB] = {0};

    int ids[TF_MAX_SEQ_LEN];
    int n = 0;
    for (size_t i = 0; prompt[i] && n < m->max_seq_len; i++) {
        uint8_t id = gru_char_to_id(prompt[i]);
        if (id != 0) {
            ids[n++] = id;
        }
    }
    for (int i = 0; i < n; i++) {
        bool is_last = (i == n - 1);
        tf_forward_step(m, &st, (uint8_t)ids[i], is_last, is_last ? probs : NULL);
    }

    printf("  \"%s\" -> ", prompt);
    for (int k = 0; k < 6; k++) {
        int best = -1;
        float best_p = -1.0f;
        for (int i = 1; i < m->vocab_size; i++) {
            if (probs[i] > best_p) {
                best_p = probs[i];
                best = i;
            }
        }
        if (best < 0 || best_p <= 0.0f) {
            break;
        }
        char c = gru_id_to_char((uint8_t)best);
        printf("%c(%.0f%%) ", c == ' ' ? '_' : c, best_p * 100.0f);
        probs[best] = -1.0f;
    }
    printf("\n");
}

static void verify_rollback(const tf_model_t *m)
{
    static tf_state_t st1, st2;
    float p1[TF_MAX_VOCAB] = {0}, p2[TF_MAX_VOCAB] = {0};
    const char *full = "zhongguo";
    const char *short_p = "zhon";

    /* Run "zhongguo", then roll back to "zhon" and re-run last char 'n' */
    tf_state_reset(&st1);
    for (size_t i = 0; full[i]; i++) {
        tf_forward_step(m, &st1, gru_char_to_id(full[i]), false, NULL);
    }
    tf_state_truncate(&st1, 3);
    tf_forward_step(m, &st1, gru_char_to_id('n'), true, p1);

    /* Fresh run on "zhon" */
    tf_state_reset(&st2);
    for (size_t i = 0; short_p[i]; i++) {
        bool last = (short_p[i + 1] == '\0');
        tf_forward_step(m, &st2, gru_char_to_id(short_p[i]), last, last ? p2 : NULL);
    }

    float max_diff = 0.0f;
    for (int i = 0; i < m->vocab_size; i++) {
        float d = fabsf(p1[i] - p2[i]);
        if (d > max_diff) {
            max_diff = d;
        }
    }
    printf("\nKV-Cache Backspace rollback max_diff = %.8f (expected 0)\n", max_diff);
    assert(max_diff < 1e-6f);
}

int main(int argc, char **argv)
{
    const char *path = (argc > 1) ? argv[1] : "models/models.bin";
    FILE *f = fopen(path, "rb");
    if (!f) {
        perror("fopen");
        return 1;
    }
    fseek(f, 0, SEEK_END);
    long fsz = ftell(f);
    fseek(f, 0, SEEK_SET);
    uint8_t *buf = (uint8_t *)malloc((size_t)fsz);
    if (!buf || fread(buf, 1, (size_t)fsz, f) != (size_t)fsz) {
        fprintf(stderr, "read failed\n");
        fclose(f);
        free(buf);
        return 1;
    }
    fclose(f);

    pack_hdr_t hdr;
    memcpy(&hdr, buf, sizeof(hdr));
    printf("Loaded KGRU pack: %u models, %u bytes\n", hdr.count, hdr.total_size);

    const pack_entry_t *entries = (const pack_entry_t *)(buf + sizeof(pack_hdr_t));
    int found = 0;
    for (uint16_t i = 0; i < hdr.count; i++) {
        if (strstr(entries[i].name, "_tf") == NULL) {
            continue;
        }
        found++;
        tf_model_t m;
        if (!tf_model_load(&m, buf + entries[i].offset, entries[i].size)) {
            fprintf(stderr, "failed to load %s\n", entries[i].name);
            free(buf);
            return 1;
        }
        printf("\n=== C INT8 Transformer: %s (L=%u D=%u H=%u/%u FF=%u CTX=%u, %u bytes) ===\n",
               entries[i].name, m.num_layers, m.dim, m.n_heads, m.n_kv_heads, m.ff_dim, m.max_seq_len, entries[i].size);

        if (strncmp(entries[i].name, "english", 7) == 0) {
            run_prompt(&m, "th");
            run_prompt(&m, "hello wor");
            run_prompt(&m, "i would l");
            run_prompt(&m, "the keyb");
            run_prompt(&m, "in the m");
            run_prompt(&m, "return ");
            run_prompt(&m, "there is no ");
        } else {
            run_prompt(&m, "shishang ben meiy");
            run_prompt(&m, "kongy");
            run_prompt(&m, "zhongg");
            run_prompt(&m, "zg");
            run_prompt(&m, "weish");
            run_prompt(&m, "shenm");
            run_prompt(&m, "rengong zhin");
            run_prompt(&m, "wo juede zhege ");
            run_prompt(&m, "zenme ");
        }

        verify_rollback(&m);
    }

    if (found == 0) {
        fprintf(stderr, "no Transformer models found in %s\n", path);
        free(buf);
        return 1;
    }
    free(buf);
    return 0;
}
