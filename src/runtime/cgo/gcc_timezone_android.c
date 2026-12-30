// Copyright 2026 The Go Authors. All rights reserved.
// Use of this source code is governed by a BSD-style
// license that can be found in the LICENSE file.

//go:build !goexperiment.runtimecgopurego && android

#include <stddef.h>
#include <stdint.h>
#include <sys/system_properties.h>
#include "libcgo.h"

struct timezone_arg {
	char *buf;
	int32_t size;
	int32_t len;
};

void
x_cgo_android_timezone(struct timezone_arg *arg)
{
	int n;

	if (arg == NULL || arg->buf == NULL || arg->size <= 0) {
		return;
	}
	arg->len = 0;

	_cgo_tsan_acquire();
	n = __system_property_get("persist.sys.timezone", arg->buf);
	_cgo_tsan_release();
	if (n > 0) {
		if (n >= arg->size) {
			n = arg->size - 1;
		}
		arg->buf[n] = '\0';
		arg->len = n;
	}
}
