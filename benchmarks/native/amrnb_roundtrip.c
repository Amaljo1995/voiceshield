/* AMR-NB 12.2 kbit/s round trip for telephony evaluation.
 * ffmpeg in this environment can decode AMR-NB but has no AMR encoder,
 * so encoding uses the system OpenCORE AMR-NB library.
 *
 * Usage: amrnb_roundtrip input.s16le output.s16le
 * Input and output are raw 8 kHz mono signed 16-bit little-endian PCM.
 */
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#include <opencore-amrnb/interf_dec.h>
#include <opencore-amrnb/interf_enc.h>

int main(int argc, char **argv) {
    if (argc != 3) {
        fprintf(stderr, "usage: %s input.s16le output.s16le\n", argv[0]);
        return 2;
    }
    FILE *in = fopen(argv[1], "rb");
    FILE *out = fopen(argv[2], "wb");
    if (!in || !out) {
        fprintf(stderr, "could not open pcm files\n");
        return 1;
    }
    void *enc = Encoder_Interface_init(0);
    void *dec = Decoder_Interface_init();
    if (!enc || !dec) {
        fprintf(stderr, "amr init failed\n");
        return 1;
    }
    short frame[160];
    unsigned char coded[64];
    short decoded[160];
    while (1) {
        size_t n = fread(frame, sizeof(short), 160, in);
        if (n == 0) break;
        if (n < 160) {
            memset(frame + n, 0, (160 - n) * sizeof(short));
        }
        int nbytes = Encoder_Interface_Encode(enc, MR122, frame, coded, 0);
        if (nbytes <= 0) {
            fprintf(stderr, "encode failed\n");
            return 1;
        }
        Decoder_Interface_Decode(dec, coded, decoded, 0);
        fwrite(decoded, sizeof(short), n, out);
        if (n < 160) break;
    }
    Encoder_Interface_exit(enc);
    Decoder_Interface_exit(dec);
    fclose(in);
    fclose(out);
    return 0;
}
