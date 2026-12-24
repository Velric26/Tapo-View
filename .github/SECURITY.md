# Security

**Report a problem privately:** on the repository's **Security** tab, choose **Report a
vulnerability**. Please do not open a public issue for it, and leave out real passwords, addresses
and pictures. Only the latest release gets fixes. This is a spare-time project, so an answer can
take some days.

**What the app is built for:** one Windows user on one PC.

- Its web server answers only this PC and only its own pages. It has no login, so never open its
  port to a network or the internet.
- Camera passwords are encrypted for the Windows account. Any program running as that user can
  still read them, as it can read the recordings, which are not encrypted.
- Video between camera and PC is not encrypted (RTSP). Keep the cameras in a network you trust.
- The installer is not signed. Each release names its SHA-256; compare it with
  `Get-FileHash TapoCamerasSetup-<version>.exe`.
