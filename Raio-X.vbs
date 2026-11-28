' Raio-X da Musica - abre o app sem janela preta.
' Se ainda nao instalou, mostra a janela de instalacao normalmente.
Set fso = CreateObject("Scripting.FileSystemObject")
Set sh = CreateObject("WScript.Shell")
pasta = fso.GetParentFolderName(WScript.ScriptFullName)
sh.CurrentDirectory = pasta
bat = "cmd /c """ & pasta & "\INICIAR.bat"""
If fso.FileExists(pasta & "\.venv\instalado.txt") Then
  sh.Environment("PROCESS")("RAIOX_OCULTO") = "1"
  sh.Run bat, 0, False
Else
  sh.Run bat, 1, False
End If
