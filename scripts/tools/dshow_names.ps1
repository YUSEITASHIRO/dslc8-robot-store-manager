# dshow_names.ps1 - print DirectShow video input device names, one per line, in the order
# DirectShow enumerates them. OpenCV's CAP_DSHOW backend numbers cameras in this same order,
# so line N (from 0) is the name of cv2.VideoCapture(N, cv2.CAP_DSHOW). Used by cam_publisher.py
# to tell the built-in camera, the IR camera and a USB camera apart.
$src = @"
using System;
using System.Collections.Generic;
using System.Runtime.InteropServices;
using System.Runtime.InteropServices.ComTypes;

[ComImport, Guid("29840822-5B84-11D0-BD3B-00A0C911CE86"), InterfaceType(ComInterfaceType.InterfaceIsIUnknown)]
public interface ICreateDevEnum {
    [PreserveSig] int CreateClassEnumerator([In] ref Guid clsid, out IEnumMoniker e, int flags);
}

[ComImport, Guid("55272A00-42CB-11CE-8135-00AA004BB851"), InterfaceType(ComInterfaceType.InterfaceIsIUnknown)]
public interface IPropertyBag {
    [PreserveSig] int Read([MarshalAs(UnmanagedType.LPWStr)] string name, ref object val, IntPtr log);
    [PreserveSig] int Write([MarshalAs(UnmanagedType.LPWStr)] string name, ref object val);
}

public static class DShowNames {
    public static string[] Get() {
        var names = new List<string>();
        Type t = Type.GetTypeFromCLSID(new Guid("62BE5D10-60EB-11d0-BD3B-00A0C911CE86"));
        var dev = (ICreateDevEnum)Activator.CreateInstance(t);
        Guid cat = new Guid("860BB310-5D01-11d0-BD3B-00A0C911CE86");   // CLSID_VideoInputDeviceCategory
        IEnumMoniker em;
        if (dev.CreateClassEnumerator(ref cat, out em, 0) != 0 || em == null) return names.ToArray();
        IMoniker[] m = new IMoniker[1];
        while (em.Next(1, m, IntPtr.Zero) == 0) {
            object bag;
            Guid iid = typeof(IPropertyBag).GUID;
            m[0].BindToStorage(null, null, ref iid, out bag);
            object v = null;
            ((IPropertyBag)bag).Read("FriendlyName", ref v, IntPtr.Zero);
            names.Add(v as string ?? "?");
        }
        return names.ToArray();
    }
}
"@
Add-Type -TypeDefinition $src
[Console]::OutputEncoding = [System.Text.Encoding]::UTF8
[DShowNames]::Get() | ForEach-Object { Write-Output $_ }
