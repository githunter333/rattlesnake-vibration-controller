import AppKit; import WebKit
let a = CommandLine.arguments
class D: NSObject, WKNavigationDelegate {
  func webView(_ w: WKWebView, didFinish n: WKNavigation!) {
    DispatchQueue.main.asyncAfter(deadline: .now()+3) {
      let info = NSPrintInfo()
      info.paperSize = NSSize(width: 612, height: 792)
      for m in ["top","bottom","left","right"] { _ = m }
      info.topMargin = 54; info.bottomMargin = 54; info.leftMargin = 60; info.rightMargin = 60
      info.horizontalPagination = .fit; info.verticalPagination = .automatic
      info.jobDisposition = .save
      info.dictionary()[NSPrintInfo.AttributeKey.jobSavingURL] = URL(fileURLWithPath: a[2])
      let op = w.printOperation(with: info); op.showsPrintPanel = false; op.showsProgressPanel = false
      op.view?.frame = NSRect(x: 0, y: 0, width: 492, height: 684)
      op.runModal(for: NSWindow(), delegate: nil, didRun: nil, contextInfo: nil)
      DispatchQueue.main.asyncAfter(deadline: .now()+10) { NSApp.terminate(nil) }
    }
  }
}
let app = NSApplication.shared
let w = WKWebView(frame: NSRect(x: 0, y: 0, width: 492, height: 684)); let d = D(); w.navigationDelegate = d
let win = NSWindow(contentRect: w.frame, styleMask: [.borderless], backing: .buffered, defer: false); win.contentView = w
w.loadFileURL(URL(fileURLWithPath: a[1]), allowingReadAccessTo: URL(fileURLWithPath: a[1]).deletingLastPathComponent())
app.run()
