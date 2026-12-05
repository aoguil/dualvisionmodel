#ifndef NIR25_JSON_H
#define NIR25_JSON_H

#include <stdio.h>
#include "nir25.h"

bool nir25_json_decode(const char *json, nir25_frame_input_t *out);
bool nir25_json_write(FILE *file, const nir25_frame_result_t *result);

#endif
