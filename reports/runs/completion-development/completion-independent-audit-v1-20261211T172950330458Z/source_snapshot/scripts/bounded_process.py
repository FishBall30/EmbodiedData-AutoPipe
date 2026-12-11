"""Windows Job Object ownership for a command and every descendant.

The primary process starts suspended, joins a kill-on-close job, then resumes.
There is no fallback to an unowned process. Only handles belonging to this call
are terminated. This module is intentionally scoped to the Windows baseline.
"""
from __future__ import annotations
import ctypes
from ctypes import wintypes
import os
import subprocess
import time


class BasicLimits(ctypes.Structure):
    _fields_=[('PerProcessUserTimeLimit',ctypes.c_longlong),('PerJobUserTimeLimit',ctypes.c_longlong),
        ('LimitFlags',wintypes.DWORD),('MinimumWorkingSetSize',ctypes.c_size_t),('MaximumWorkingSetSize',ctypes.c_size_t),
        ('ActiveProcessLimit',wintypes.DWORD),('Affinity',ctypes.c_size_t),('PriorityClass',wintypes.DWORD),('SchedulingClass',wintypes.DWORD)]


class IoCounters(ctypes.Structure):
    _fields_=[(name,ctypes.c_ulonglong)for name in ('ReadOperationCount','WriteOperationCount','OtherOperationCount','ReadTransferCount','WriteTransferCount','OtherTransferCount')]


class ExtendedLimits(ctypes.Structure):
    _fields_=[('BasicLimitInformation',BasicLimits),('IoInfo',IoCounters),('ProcessMemoryLimit',ctypes.c_size_t),
        ('JobMemoryLimit',ctypes.c_size_t),('PeakProcessMemoryUsed',ctypes.c_size_t),('PeakJobMemoryUsed',ctypes.c_size_t)]


class ThreadEntry(ctypes.Structure):
    _fields_=[('dwSize',wintypes.DWORD),('cntUsage',wintypes.DWORD),('th32ThreadID',wintypes.DWORD),
        ('th32OwnerProcessID',wintypes.DWORD),('tpBasePri',wintypes.LONG),('tpDeltaPri',wintypes.LONG),('dwFlags',wintypes.DWORD)]


class ProcessIds(ctypes.Structure):
    _fields_=[('NumberOfAssignedProcesses',wintypes.DWORD),('NumberOfProcessIdsInList',wintypes.DWORD),('ProcessIdList',ctypes.c_size_t*1024)]


def kernel():
    if os.name!='nt':raise RuntimeError('this process ownership implementation requires Windows')
    dll=ctypes.WinDLL('kernel32',use_last_error=True)
    signatures={
        'CreateJobObjectW':([ctypes.c_void_p,wintypes.LPCWSTR],wintypes.HANDLE),
        'SetInformationJobObject':([wintypes.HANDLE,ctypes.c_int,ctypes.c_void_p,wintypes.DWORD],wintypes.BOOL),
        'QueryInformationJobObject':([wintypes.HANDLE,ctypes.c_int,ctypes.c_void_p,wintypes.DWORD,ctypes.c_void_p],wintypes.BOOL),
        'AssignProcessToJobObject':([wintypes.HANDLE,wintypes.HANDLE],wintypes.BOOL),
        'TerminateJobObject':([wintypes.HANDLE,wintypes.UINT],wintypes.BOOL),
        'CloseHandle':([wintypes.HANDLE],wintypes.BOOL),
        'OpenProcess':([wintypes.DWORD,wintypes.BOOL,wintypes.DWORD],wintypes.HANDLE),
        'GetProcessTimes':([wintypes.HANDLE,*([ctypes.POINTER(wintypes.FILETIME)]*4)],wintypes.BOOL),
        'GetExitCodeProcess':([wintypes.HANDLE,ctypes.POINTER(wintypes.DWORD)],wintypes.BOOL),
        'CreateToolhelp32Snapshot':([wintypes.DWORD,wintypes.DWORD],wintypes.HANDLE),
        'Thread32First':([wintypes.HANDLE,ctypes.POINTER(ThreadEntry)],wintypes.BOOL),
        'Thread32Next':([wintypes.HANDLE,ctypes.POINTER(ThreadEntry)],wintypes.BOOL),
        'OpenThread':([wintypes.DWORD,wintypes.BOOL,wintypes.DWORD],wintypes.HANDLE),
        'ResumeThread':([wintypes.HANDLE],wintypes.DWORD)}
    for name,(arguments,result)in signatures.items():
        function=getattr(dll,name);function.argtypes=arguments;function.restype=result
    return dll


def active_process(pid):
    """Read-only test helper; it never sends a signal to the given PID."""
    api=kernel();handle=api.OpenProcess(0x1000,False,pid)
    if not handle:return False
    try:
        code=wintypes.DWORD()
        if not api.GetExitCodeProcess(handle,ctypes.byref(code)):raise ctypes.WinError(ctypes.get_last_error())
        return code.value==259
    finally:api.CloseHandle(handle)


def job_pids(api,job):
    value=ProcessIds()
    if not api.QueryInformationJobObject(job,3,ctypes.byref(value),ctypes.sizeof(value),None):raise ctypes.WinError(ctypes.get_last_error())
    if value.NumberOfAssignedProcesses>1024:raise RuntimeError('owned job exceeded bounded PID record size')
    return [int(value.ProcessIdList[i])for i in range(value.NumberOfProcessIdsInList)]


def resume_primary(api,pid):
    snapshot=api.CreateToolhelp32Snapshot(0x4,0)
    if snapshot==ctypes.c_void_p(-1).value:raise ctypes.WinError(ctypes.get_last_error())
    try:
        entry=ThreadEntry();entry.dwSize=ctypes.sizeof(entry);found=[]
        present=api.Thread32First(snapshot,ctypes.byref(entry))
        while present:
            if entry.th32OwnerProcessID==pid:found.append(entry.th32ThreadID)
            present=api.Thread32Next(snapshot,ctypes.byref(entry))
        if len(found)!=1:raise RuntimeError('expected one suspended primary thread before execution')
        thread=api.OpenThread(0x2,False,found[0])
        if not thread:raise ctypes.WinError(ctypes.get_last_error())
        try:
            if api.ResumeThread(thread)==0xffffffff:raise ctypes.WinError(ctypes.get_last_error())
        finally:api.CloseHandle(thread)
    finally:api.CloseHandle(snapshot)


def run_owned(command,*,cwd,stdout,stderr,timeout):
    if type(timeout)not in(int,float)or timeout<=0:raise ValueError('positive timeout required')
    api=kernel();job=api.CreateJobObjectW(None,None)
    if not job:raise ctypes.WinError(ctypes.get_last_error())
    process=None;process_handle=None;assigned=False
    result={'ownership':'Windows Job Object, suspended-before-assignment, kill-on-close','timed_out':False,
        'cleanup_success':False,'pids_before_cleanup':[]}
    try:
        limits=ExtendedLimits();limits.BasicLimitInformation.LimitFlags=0x2000
        if not api.SetInformationJobObject(job,9,ctypes.byref(limits),ctypes.sizeof(limits)):raise ctypes.WinError(ctypes.get_last_error())
        process=subprocess.Popen(command,cwd=cwd,stdout=stdout,stderr=stderr,creationflags=0x4)
        result['primary_pid']=process.pid
        process_handle=api.OpenProcess(0x100|0x1|0x1000,False,process.pid)
        if not process_handle:raise ctypes.WinError(ctypes.get_last_error())
        times=[wintypes.FILETIME()for _ in range(4)]
        if not api.GetProcessTimes(process_handle,*[ctypes.byref(t)for t in times]):raise ctypes.WinError(ctypes.get_last_error())
        result['primary_creation_filetime_100ns']=(times[0].dwHighDateTime<<32)|times[0].dwLowDateTime
        if not api.AssignProcessToJobObject(job,process_handle):raise ctypes.WinError(ctypes.get_last_error())
        assigned=True;resume_primary(api,process.pid)
        try:result['exit_code']=process.wait(timeout=timeout)
        except subprocess.TimeoutExpired:result.update(timed_out=True,exit_code=124)
        result['pids_before_cleanup']=job_pids(api,job)
        if result['pids_before_cleanup']:
            if not api.TerminateJobObject(job,124 if result['timed_out']else 125):raise ctypes.WinError(ctypes.get_last_error())
            process.wait(timeout=10)
            deadline=time.monotonic()+10
            while job_pids(api,job)and time.monotonic()<deadline:time.sleep(.05)
        result['pids_after_cleanup']=job_pids(api,job)
        result['cleanup_success']=not result['pids_after_cleanup']
        if not result['cleanup_success']:raise RuntimeError('owned process tree cleanup not confirmed')
        if not result['timed_out']and result['pids_before_cleanup']:
            result['orphan_descendants_cleaned']=True
            result['exit_code']=125
        return result
    finally:
        # Every failure path cleans only this call's suspended/owned process.
        try:
            if process is not None:
                if assigned:api.TerminateJobObject(job,125)
                elif process.poll()is None:process.terminate()
        finally:
            if process_handle:api.CloseHandle(process_handle)
            api.CloseHandle(job)
        if process is not None and process.poll()is None:process.wait(timeout=10)
