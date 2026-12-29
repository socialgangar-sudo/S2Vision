package com.venice.s2vision

import android.app.Activity
import android.content.Context
import android.content.Intent
import android.graphics.Bitmap
import android.graphics.Canvas
import android.graphics.Color
import android.graphics.PixelFormat
import android.graphics.Paint
import android.graphics.Rect
import android.media.ImageReader
import android.media.projection.MediaProjection
import android.media.projection.MediaProjectionManager
import android.os.Bundle
import android.os.Handler
import android.os.Looper
import android.provider.Settings
import android.view.Gravity
import android.view.WindowManager
import android.widget.Button
import android.widget.LinearLayout
import android.widget.TextView
import org.opencv.android.OpenCVLoader
import org.opencv.android.Utils
import org.opencv.core.Core
import org.opencv.core.Mat
import org.opencv.core.Scalar
import org.opencv.imgproc.Imgproc
import java.util.concurrent.Executors

class MainActivity : Activity() {

    private var projection: MediaProjection? = null
    private var overlayView: OverlayView? = null
    private var imageReader: ImageReader? = null
    private var running = false
    private val handler = Handler(Looper.getMainLooper())
    private val exec = Executors.newSingleThreadExecutor()

    private lateinit var wm: WindowManager
    private var screenW = 0
    private var screenH = 0
    private var screenDpi = 0

    private val REQ_PROJ = 1001

    override fun onCreate(savedInstanceState: Bundle?) {
        super.onCreate(savedInstanceState)
        if (!OpenCVLoader.initLocal()) {
            finish()
            return
        }

        wm = getSystemService(Context.WINDOW_SERVICE) as WindowManager
        val dm = resources.displayMetrics
        screenW = dm.widthPixels
        screenH = dm.heightPixels
        screenDpi = dm.densityDpi

        val ll = LinearLayout(this)
        ll.orientation = LinearLayout.VERTICAL
        ll.setPadding(40, 80, 40, 40)

        val title = TextView(this).apply {
            text = "S2Vision WH"
            textSize = 24f
            setTextColor(Color.GREEN)
        }

        val btnStart = Button(this).apply {
            text = "СТАРТ"
            setOnClickListener { requestProjection() }
        }

        val btnStop = Button(this).apply {
            text = "СТОП"
            setOnClickListener { stopAll() }
        }

        ll.addView(title)
        ll.addView(btnStart)
        ll.addView(btnStop)
        setContentView(ll)

        if (!Settings.canDrawOverlays(this)) {
            startActivity(Intent(Settings.ACTION_MANAGE_OVERLAY_PERMISSION))
        }
    }

    private fun requestProjection() {
        val mpm = getSystemService(Context.MEDIA_PROJECTION_SERVICE) as MediaProjectionManager
        startActivityForResult(mpm.createScreenCaptureIntent(), REQ_PROJ)
    }

    override fun onActivityResult(requestCode: Int, resultCode: Int, data: Intent?) {
        super.onActivityResult(requestCode, resultCode, data)
        if (requestCode == REQ_PROJ && resultCode == RESULT_OK && data != null) {
            val mpm = getSystemService(Context.MEDIA_PROJECTION_SERVICE) as MediaProjectionManager
            projection = mpm.getMediaProjection(resultCode, data)
            startOverlay()
        }
    }

    private fun startOverlay() {
        if (overlayView == null) {
            overlayView = OverlayView(this)
            val params = WindowManager.LayoutParams(
                WindowManager.LayoutParams.MATCH_PARENT,
                WindowManager.LayoutParams.MATCH_PARENT,
                WindowManager.LayoutParams.TYPE_APPLICATION_OVERLAY,
                WindowManager.LayoutParams.FLAG_NOT_FOCUSABLE or
                        WindowManager.LayoutParams.FLAG_NOT_TOUCHABLE or
                        WindowManager.LayoutParams.FLAG_LAYOUT_IN_SCREEN,
                PixelFormat.TRANSLUCENT
            )
            params.gravity = Gravity.TOP or Gravity.START
            wm.addView(overlayView, params)
        }

        // Тестовая рамка по всему экрану — чтобы проверить, что оверлей рисует
        overlayView?.setTestMode(true)

        imageReader = ImageReader.newInstance(screenW, screenH, PixelFormat.RGBA_8888, 2)
        projection?.createVirtualDisplay(
            "s2v", screenW, screenH, screenDpi,
            WindowManager.LayoutParams.FLAG_SECURE,
            imageReader?.surface, null, handler
        )

        running = true
        imageReader?.setOnImageAvailableListener({ reader ->
            if (!running) return@setOnImageAvailableListener
            val image = reader.acquireLatestImage() ?: return@setOnImageAvailableListener
            val plane = image.planes[0]
            val buf = plane.buffer
            val bmp = Bitmap.createBitmap(image.width, image.height, Bitmap.Config.ARGB_8888)
            bmp.copyPixelsFromBuffer(buf)
            image.close()

            exec.execute {
                val boxes = detectRed(bmp)
                handler.post { overlayView?.update(boxes) }
                bmp.recycle()
            }
        }, handler)
    }

    private fun detectRed(bmp: Bitmap): List<Rect> {
        val rgba = Mat()
        Utils.bitmapToMat(bmp, rgba)

        val rgb = Mat()
        Imgproc.cvtColor(rgba, rgb, Imgproc.COLOR_RGBA2RGB)

        val hsv = Mat()
        Imgproc.cvtColor(rgb, hsv, Imgproc.COLOR_RGB2HSV)

        val mask = Mat()
        Core.inRange(hsv, Scalar(0.0, 80.0, 80.0), Scalar(12.0, 255.0, 255.0), mask)

        val contours = ArrayList<org.opencv.core.MatOfPoint>()
        val hierarchy = Mat()
        Imgproc.findContours(mask, contours, hierarchy, Imgproc.RETR_EXTERNAL, Imgproc.CHAIN_APPROX_SIMPLE)

        val boxes = ArrayList<Rect>()
        for (c in contours) {
            val r = Imgproc.boundingRect(c)
            if (r.width in 10..200 && r.height in 20..350) {
                boxes.add(Rect(r.x, r.y, r.x + r.width, r.y + r.height))
            }
        }

        rgba.release(); rgb.release(); hsv.release(); mask.release(); hierarchy.release()
        contours.forEach { it.release() }
        return boxes
    }

    private fun stopAll() {
        running = false
        try {
            projection?.stop()
        } catch (_: Exception) {}
        projection = null
        imageReader?.close()
        imageReader = null
        overlayView?.let { wm.removeView(it) }
        overlayView = null
    }

    override fun onDestroy() {
        stopAll()
        super.onDestroy()
    }

    class OverlayView(ctx: Context) : android.view.View(ctx) {
        private val boxes = ArrayList<Rect>()
        private var testMode = false

        private val fill = Paint().apply {
            color = Color.argb(60, 255, 0, 0)
            style = Paint.Style.FILL
        }
        private val stroke = Paint().apply {
            color = Color.RED
            style = Paint.Style.STROKE
            strokeWidth = 4f
        }

        fun setTestMode(on: Boolean) {
            testMode = on
            invalidate()
        }

        fun update(list: List<Rect>) {
            boxes.clear()
            boxes.addAll(list)
            invalidate()
        }

        override fun onDraw(canvas: Canvas) {
            super.onDraw(canvas)
            if (testMode) {
                canvas.drawRect(10f, 10f, width - 10f, height - 10f, stroke)
            }
            for (r in boxes) {
                canvas.drawRect(r.left.toFloat(), r.top.toFloat(), r.right.toFloat(), r.bottom.toFloat(), fill)
                canvas.drawRect(r.left.toFloat(), r.top.toFloat(), r.right.toFloat(), r.bottom.toFloat(), stroke)
            }
        }
    }
}
