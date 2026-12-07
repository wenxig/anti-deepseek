#ifndef ANTI_DEEPSEEK_H
#define ANTI_DEEPSEEK_H
#ifdef __cplusplus
extern "C" {
#endif
typedef struct ad_image ad_image;
/* Inputs are NUL-terminated UTF-8. Free each returned JSON string once with
 * ad_string_free. Errors are objects with an "error" string. */
char *ad_text(const char *text);
char *ad_username(const char *name);
/* Pass an empty output slot. On success returns "{}". Reuse the handle for
 * subsequent images. Close once after all predictions have returned. */
char *ad_image_open(const char *encoder_path, ad_image **out);
char *ad_image_predict(const ad_image *model, const char *image_path);
void ad_image_close(ad_image *model);
void ad_string_free(char *json);
#ifdef __cplusplus
}
#endif
#endif
