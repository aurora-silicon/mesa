/*
 * Copyright 2026 Aurora Silicon
 * SPDX-License-Identifier: MIT
 */
#if defined(_MSC_VER) || defined(__MINGW32__)
#error "win32-host/windows.h is a host-test stub and must not be included in Windows builds"
#endif
/* Just enough of Windows to compile agx_device_d3dkmt.c on another host, for
 * test-d3dkmt-present-order.c. Nothing here waits, and there is one thread. */
#pragma once
#include <pthread.h>
#include <stdint.h>
#include <stddef.h>
typedef void *HANDLE, *PVOID, *LPVOID, *HMODULE, *HWND, *HDC;
typedef int32_t LONG, NTSTATUS, HRESULT, INT, BOOL;
typedef uint32_t DWORD, ULONG, UINT;
typedef uint8_t BYTE, BOOLEAN, UCHAR;
typedef uint16_t WORD, USHORT;
typedef uint16_t WCHAR;
typedef const WCHAR *LPCWSTR;
typedef const char *LPCSTR;
typedef uintptr_t ULONG_PTR, UINT_PTR, DWORD_PTR;
typedef size_t SIZE_T;
typedef int64_t LONGLONG, LONG64;
typedef uint64_t ULONGLONG, DWORD64;
typedef union { struct { DWORD LowPart; LONG HighPart; }; LONGLONG QuadPart; } LARGE_INTEGER;
typedef struct { DWORD LowPart; LONG HighPart; } LUID;
typedef struct { void *p; } SRWLOCK, CONDITION_VARIABLE, CRITICAL_SECTION;
typedef struct { DWORD nLength; void *sd; BOOL inherit; } SECURITY_ATTRIBUTES;
#define SRWLOCK_INIT {0}
#define CONDITION_VARIABLE_INIT {0}
#define TRUE 1
#define FALSE 0
#define INFINITE 0xffffffffu
#define WINAPI
#define CALLBACK
#define APIENTRY
#define WAIT_OBJECT_0 0u
#define WAIT_TIMEOUT 258u
#define WRITE_WATCH_FLAG_RESET 1u
#define GENERIC_ALL 0x10000000u
#define InitializeSRWLock(l) ((void)(l))
#define AcquireSRWLockExclusive(l) ((void)(l))
#define ReleaseSRWLockExclusive(l) ((void)(l))
#define AcquireSRWLockShared(l) ((void)(l))
#define ReleaseSRWLockShared(l) ((void)(l))
#define InitializeConditionVariable(l) ((void)(l))
#define WakeAllConditionVariable(l) ((void)(l))
static inline BOOL SleepConditionVariableSRW(CONDITION_VARIABLE *c, SRWLOCK *l, DWORD ms, ULONG f) { (void)c; (void)l; (void)ms; (void)f; return 0; }
#define MemoryBarrier() __sync_synchronize()
#define YieldProcessor() ((void)0)
UINT GetWriteWatch(DWORD flags, PVOID base, SIZE_T size, PVOID *addrs, ULONG_PTR *count, DWORD *gran);
UINT ResetWriteWatch(LPVOID base, SIZE_T size);
static inline BOOL QueryPerformanceCounter(LARGE_INTEGER *v) { v->QuadPart = 0; return 1; }
static inline BOOL QueryPerformanceFrequency(LARGE_INTEGER *v) { v->QuadPart = 1; return 1; }
static inline ULONGLONG GetTickCount64(void) { return 0; }
static inline BOOL CloseHandle(HANDLE h) { (void)h; return 1; }
static inline DWORD WaitForSingleObject(HANDLE h, DWORD ms) { (void)h; (void)ms; return 0; }
static inline void Sleep(DWORD ms) { (void)ms; }
static inline void OutputDebugStringA(LPCSTR s) { (void)s; }
static inline DWORD GetCurrentThreadId(void) { return 1; }
static inline DWORD GetLastError(void) { return 0; }
static inline HANDLE CreateEventW(void *a, BOOL m, BOOL i, LPCWSTR n) { (void)a; (void)m; (void)i; (void)n; return 0; }

#define INVALID_HANDLE_VALUE ((HANDLE)(intptr_t)-1)
#define PAGE_READWRITE 4u
#define FILE_MAP_ALL_ACCESS 0xf001fu
#define TIMER_ALL_ACCESS 0x1f0003u
#define ERROR_ALREADY_EXISTS 183u
#define FILE_APPEND_DATA 4u
#define FILE_SHARE_READ 1u
#define FILE_SHARE_WRITE 2u
#define FILE_SHARE_DELETE 4u
#define OPEN_ALWAYS 4u
#define FILE_ATTRIBUTE_NORMAL 128u
typedef struct { WORD wYear, wMonth, wDayOfWeek, wDay, wHour, wMinute, wSecond, wMilliseconds; } SYSTEMTIME;
typedef struct { ULONG Length; HANDLE RootDirectory; void *ObjectName; ULONG Attributes; void *sd, *qos; } OBJECT_ATTRIBUTES;
