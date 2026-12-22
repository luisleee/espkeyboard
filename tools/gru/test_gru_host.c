/*
 * Host-side test for main/gru_infer.c against packed models/models.bin.
 * Build:
 *   gcc -O2 -Wall -Wextra -Werror -Imain tools/gru/test_gru_host.c main/gru_infer.c -lm -o /tmp/test_gru_host
 * Run:
 *   /tmp/test_gru_host models/models.bin
 */
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include "gru_infer.h"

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

static void run_prompt(const gru_model_t *m, const char *prompt)
{
    gru_state_t st;
    gru_state_reset(&st);
    for (size_t i = 0; prompt[i]; i++) {
        uint8_t id = gru_char_to_id(prompt[i]);
        if (id != 0) {
            gru_step(m, &st, id);
        }
    }
    float probs[GRU_MAX_VOCAB] = {0};
    gru_predict_probs(m, &st, probs);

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
    if (hdr.magic != 0x5552474BU || hdr.version != 1) {
        fprintf(stderr, "bad pack magic 0x%08x\n", hdr.magic);
        free(buf);
        return 1;
    }
    printf("Loaded KGRU pack: %u models, %u bytes\n", hdr.count, hdr.total_size);

    const pack_entry_t *entries = (const pack_entry_t *)(buf + sizeof(pack_hdr_t));
    for (uint16_t i = 0; i < hdr.count; i++) {
        gru_model_t m;
        if (!gru_model_load(&m, buf + entries[i].offset, entries[i].size)) {
            fprintf(stderr, "failed to load model %s\n", entries[i].name);
            free(buf);
            return 1;
        }
        printf("\n=== C INT8 Engine: %s (V=%u E=%u H=%u L=%u, %u bytes) ===\n",
               entries[i].name, m.vocab_size, m.embed_dim, m.hidden_dim, m.num_layers, entries[i].size);
        if (strcmp(entries[i].name, "english_gru") == 0) {
            run_prompt(&m, "th");
            run_prompt(&m, "hello wor");
            run_prompt(&m, "i would l");
            run_prompt(&m, "the keyb");
            run_prompt(&m, "in the m");
            run_prompt(&m, "predict ");
        } else {
            run_prompt(&m, "shishang ben meiy");
            run_prompt(&m, "kongy");
            run_prompt(&m, "runtu ");
            run_prompt(&m, "baicaoy");
            run_prompt(&m, "lux");
            run_prompt(&m, "zhon");
            run_prompt(&m, "zhongg");
            run_prompt(&m, "zg");
            run_prompt(&m, "wo xiang ");
            run_prompt(&m, "bu zai chenmo zhong ");
        }
    }

    free(buf);
    return 0;
}
